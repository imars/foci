# src/runtime/developer_a2a_server.py
"""A2A server wrapping a Foci `DeveloperAgent`.

External A2A clients (other Lokis, ADK / LangGraph / BeeAI peers,
third-party agents) discover this server via the agent card at
`/.well-known/agent-card.json`, then drive it over HTTP+JSON-RPC.
The server bridges A2A's task-oriented stateful protocol to the
Developer's session-oriented one:

    A2A *conversation* (context_id)  ↔  foci.DeveloperAgent.Session
    A2A context_id                   ↔  Session.task_slug
    one A2A Task                     ↔  one Developer turn
                                        (fresh task.id per turn)
    A2A Message.parts                ↔  `prompt` arg to Session.send()
    A2A Artifact                     ↔  the CLI's stdout for that turn
    WORKING → COMPLETED              ↔  sync subprocess returns

Multi-turn pattern (load-bearing — see `find_or_new` below):
each user turn is a fresh A2A Task with conversation continuity
carried by `context_id`. We complete the Task after the turn
(terminal A2A state). The next user message arrives with the
same `context_id` but typically no `task_id`; the SDK allocates
a fresh `task_id`, and we look up the foci Session by the shared
`context_id` via `find_or_new(task_slug=…)`. This sidesteps the
SDK constraint that a Task can't be resumed once its ActiveTask
consumer has shut down — a constraint long-running multi-step
agents (e.g. LangGraph) work around with a long-lived `execute()`
coroutine awaiting more messages on a queue, but our
`DeveloperAgent.send` is a one-shot sync call so that pattern
doesn't fit cleanly.

`DeveloperAgent.new_session` accepts a `session_id=` override so
the foci `Session.id` matches the SDK-allocated A2A `task.id` on
the *first* turn of a new conversation (a small convenience —
makes session JSON greppable by the wire-visible task.id at
allocation time). After that the two ids diverge: each new turn
has a fresh A2A `task.id` while the foci Session keeps its id.

Auth: HTTP Bearer is supported via `--bearer-token` /
`--bearer-token-env`. The well-known agent card stays public
(clients fetch it to discover that auth is required); every other
route is gated. Binding to a non-loopback host without auth is
refused by default — pass `--allow-no-auth` to opt out for local
testing. OAuth2 / OIDC / mTLS are deliberately out of scope here;
they live behind a follow-up.

Boundaries (what this PR does NOT do; deliberate phase ordering):
- No OAuth2 / OIDC / mTLS auth schemes (Bearer only).
- Push notifications are opt-in via `--enable-push-notifications`.
  When the flag is set the agent card advertises
  `capabilities.push_notifications=True`, the request handler accepts
  `tasks/pushNotificationConfig/*` JSON-RPC methods, and outbound
  POSTs are HMAC-SHA256 signed (see `src/runtime/_a2a_push.py`).
  Default off so existing callers stay bit-identical.

Entrypoint:
    python -m src.runtime.developer_a2a_server --host 127.0.0.1 --port 10001

The `DeveloperAgent` lives in-process and persists session metadata
under `--data-dir` (defaults to `data/developer-a2a/`), sibling to
the existing `data/developer/` (PARuntime-dispatched) and
`data/developer-sub/` (MCP-spawned peer) trees so operators can tell
at a glance which sessions came from where.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from pathlib import Path
from typing import AsyncIterator, List, Optional
from uuid import uuid4

import click
import httpx
import uvicorn
from a2a.helpers import (
    new_task_from_user_message,
    new_text_message,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import (
    InMemoryPushNotificationConfigStore,
    InMemoryTaskStore,
    TaskUpdater,
)
from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentExtension,
    AgentInterface,
    Part,
    TaskState,
)
from starlette.applications import Starlette
from starlette.middleware import Middleware

from src.agents.developer import (
    BackendCalledProcessError,
    BackendCancelledError,
    BackendTimeoutError,
    DeveloperAgent,
    UnknownSessionError,
)
from src.runtime._a2a_auth import BearerAuthMiddleware
from src.runtime._a2a_oauth import (
    JWTValidator,
    OAuth2Config,
    OIDCConfig,
    build_validator,
)
from src.runtime._a2a_push import (
    PushNotificationSSRFError,
    SignedPushNotificationSender,
)
from src.runtime._a2a_ssrf_transport import _SSRFGuardedTransport
from src.runtime.developer_a2a_skills import DEFAULT_SKILLS


logger = logging.getLogger(__name__)


#: Phase 5 — A2A extension URI for opt-in long-lived multi-turn Tasks.
#: Clients include this string in `Message.extensions` on the first
#: SendMessage of a conversation to request that the executor end
#: each turn in `INPUT_REQUIRED` (interrupted, not terminal) instead
#: of `COMPLETED` (terminal). The SDK's ActiveTask keeps an
#: INPUT_REQUIRED-state task alive and dispatches follow-up messages
#: with the same `task_id` back into `execute()` — true multi-turn
#: under one Task, matching the A2A spec's stateful Task model.
#:
#: Default off — clients that don't include the URI get the existing
#: PR #456 / Phase 4 one-shot behaviour: each turn is a fresh Task,
#: continuity flows through `context_id`. Backwards-compatible.
#:
#: Stickiness: inspected once on the first turn; on every subsequent
#: turn we detect "follow-up" by checking
#: `context.current_task.status.state == INPUT_REQUIRED` rather than
#: re-reading `Message.extensions`. A follow-up message that omits
#: the URI does NOT downgrade an active long-lived Task to one-shot
#: — design doc §4.1.
#:
#: Advertised on the agent card via `AgentCapabilities.extensions`
#: with `required=False`, so clients ignoring the extension still
#: get a working agent (one-shot mode).
LONG_LIVED_EXT_URI = "https://foci.dev/a2a/extensions/long-lived/v1"


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------


class DeveloperAgentExecutor(AgentExecutor):
    """Bridge between A2A's task lifecycle and `DeveloperAgent.send`.

    Each `execute()` call follows the same shape:
    1. Resolve the foci Session via `find_or_new(task_slug=
       context_id, session_id=context.task_id)`. A new conversation
       allocates a fresh Session whose id is seeded from the SDK-
       allocated A2A task.id; subsequent turns under the same
       context find that Session by slug regardless of the new
       turn's task.id.
    2. Push a WORKING status update so streaming clients see liveness.
    3. Run the (sync, blocking) `developer.send()` call in a thread so
       the event loop stays free.
    4. Push the response as a text artifact and a COMPLETED status.

    Failures from the CLI (`BackendCalledProcessError`,
    `BackendTimeoutError`) become FAILED status updates with the
    error tail in the message. `UnknownSessionError` is also
    surfaced as FAILED — under `find_or_new` semantics this only
    fires if the foci Session is closed in another thread between
    `find_or_new` and `dev.send` (a concurrent-close race; rare
    under the current single-Developer-per-server model but the
    handler hedges against it).
    """

    def __init__(
        self,
        developer: DeveloperAgent,
        *,
        default_cwd: Optional[str] = None,
    ) -> None:
        """Wrap a `DeveloperAgent` for A2A dispatch.

        `default_cwd` flows through to `find_or_new(cwd=…)` on each
        new-Session allocation, so the operator-provided working
        directory is what the Developer's CLI subprocess inherits.
        Per-session cwd is fixed at allocation; subsequent turns
        within the same conversation keep their initial cwd even if
        the server's `default_cwd` changes (re-bound only by spinning
        up a new server).
        """
        self.developer = developer
        self._default_cwd = default_cwd

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        # Phase 5 — detect follow-up vs first turn:
        # - **Follow-up turn** of a long-lived Task: the previous turn
        #   ended with `INPUT_REQUIRED`, the SDK's ActiveTask kept the
        #   task alive, and a new message with the same `task_id`
        #   arrived. `context.current_task` is set to that task with
        #   its prior status. We reuse it instead of minting a fresh
        #   Task — re-enqueueing would emit a duplicate Task event
        #   that confuses streaming clients.
        # - **First turn**: no current_task or it's in some other state
        #   (e.g., a fresh Task we'll create now). Mint a new Task,
        #   enqueue the event, and inspect `Message.extensions` to
        #   decide if the client opted into long-lived mode.
        #
        # Stickiness: once a task ends `INPUT_REQUIRED`, every
        # subsequent turn is implicitly long-lived. Re-checking
        # `Message.extensions` per turn would let a client downgrade
        # by omitting the URI — design doc §4.1 explicitly forbids
        # that to keep dispatch deterministic.
        is_followup = (
            context.current_task is not None
            and context.current_task.status.state
            == TaskState.TASK_STATE_INPUT_REQUIRED
        )
        if is_followup:
            task = context.current_task
            long_lived = True  # implicit — see stickiness above
        else:
            # Always enqueue the Task event first — every turn is a fresh
            # A2A Task in one-shot mode. We mint it before any guard
            # rejection so failure paths can route through
            # `updater.failed()` instead of raising (raising hands the
            # SDK an opaque exception; FAILED status gives the client a
            # clean structured signal). Use the SDK's allocated
            # `task.id`, NOT the Session.id, so the wire identity
            # matches what the request handler is waiting for.
            task = new_task_from_user_message(context.message)
            if context.context_id:
                task.context_id = context.context_id
            await event_queue.enqueue_event(task)
            # Long-lived opt-in: client includes the spec-blessed URI
            # in `Message.extensions` on the first message. Inspected
            # ONCE on this first turn; the decision is then carried
            # by the task's `INPUT_REQUIRED` state on subsequent turns
            # (see `is_followup` above). Default off → backwards-
            # compatible with PR #456 clients that don't know about
            # extensions.
            long_lived = LONG_LIVED_EXT_URI in context.message.extensions
        updater = TaskUpdater(event_queue, task.id, task.context_id)

        prompt = context.get_user_input() or ""
        # Whitespace-only prompts shouldn't waste a CLI turn (subprocess
        # startup + LLM call for a no-op). Reject the same way as
        # missing/non-text Parts.
        if not prompt.strip():
            await updater.failed(
                message=new_text_message(
                    "DeveloperAgent only accepts non-empty text "
                    "prompts; non-text Parts and whitespace-only "
                    "prompts are not supported.",
                    context_id=task.context_id,
                    task_id=task.id,
                ),
            )
            return

        # Resolve the foci Session by `context_id` — that's the A2A
        # handle for "this conversation". A new conversation gets a
        # fresh Session; an in-flight conversation reuses its
        # existing Session even if every turn arrives as a new A2A
        # Task. The SDK's allocated `task.id` becomes the Session.id
        # ONLY when no existing Session matches the slug; thereafter
        # the foci Session.id and A2A task.id diverge cleanly.
        #
        # `context.context_id or None` is load-bearing: an empty
        # string would otherwise match `find_or_new(task_slug="")`
        # and alias every empty-context call onto one shared
        # Session — a cross-tenant transcript leak. The SDK
        # normally allocates a UUID, but defensive coding here is
        # cheap and covers hand-crafted JSON-RPC bypass paths.
        #
        # Long-lived follow-up: use the resumed task's own
        # `context_id` as the conversation handle, NOT
        # `context.context_id`. When the client's Message omits
        # `context_id` on a follow-up turn, the SDK doesn't fall
        # back to the looked-up task — it auto-generates a fresh
        # UUID (RequestContext._check_or_generate_context_id),
        # which has nothing to do with the actual conversation.
        # `task.context_id` is the authoritative source: the SDK
        # enforces `task.context_id == context.context_id` when
        # context.context_id was explicitly provided (so they can't
        # disagree on the supplied path), and is the only correct
        # value on the auto-generated path.
        slug = task.context_id if is_followup else context.context_id
        sid = self.developer.find_or_new(
            task_slug=slug or None,
            session_id=context.task_id,
            cwd=self._default_cwd,
        )

        await updater.update_status(TaskState.TASK_STATE_WORKING)

        # Pin a single artifact_id for the entire turn so the SDK's
        # append-coalescing works: append=True asks the consumer to
        # extend the artifact with this id rather than allocate a new
        # one. Without this, every add_artifact() call below would
        # auto-generate a fresh id and the SDK would log
        # "append=True for nonexistent artifact" + drop the chunk.
        artifact_id = uuid4().hex

        try:
            # Phase 4: stream chunks live as the Developer's backend
            # produces them. Each chunk surfaces to the A2A client as
            # its own `artifact_update` event with `append=True,
            # last_chunk=False`; the terminal frame below marks the
            # response complete with `last_chunk=True`. Pre-streaming
            # clients consuming sync `agent.send` still see the same
            # final-string aggregation — the Phase 1 protocol stub
            # preserved that contract.
            #
            # `DeveloperAgent.send_stream` is async-native; no
            # `asyncio.to_thread` punt needed. The agent still holds a
            # per-Session lock for the duration of the stream so two
            # concurrent A2A turns against the same context_id don't
            # corrupt the CLI's session-store JSONL by interleaving
            # writes.
            async for chunk in self.developer.send_stream(sid, prompt):
                await updater.add_artifact(
                    artifact_id=artifact_id,
                    parts=[Part(text=chunk.text)],
                    name="developer_response",
                    append=True,
                    last_chunk=False,
                )
        except UnknownSessionError as e:
            # Under `find_or_new` the session was just allocated, so
            # this only fires if a concurrent close raced the send.
            logger.warning(
                "A2A turn against session %s lost (concurrent "
                "close?): %s", sid, e,
            )
            await updater.failed(
                message=new_text_message(
                    f"unknown session {sid!r}; start a new task",
                    context_id=task.context_id,
                    task_id=task.id,
                ),
            )
            return
        except BackendCancelledError:
            # `cancel()` ran during this turn: the cancel path already
            # emitted CANCELED on the wire, so swallowing the
            # exception here avoids a double-status (CANCELED + FAILED)
            # for the same task. Without this branch the catch-all
            # below would map the cancellation onto FAILED — wrong
            # terminal state, plus a duplicate update.
            logger.info(
                "A2A turn on session %s ended via cancel()", sid,
            )
            return
        except (BackendCalledProcessError, BackendTimeoutError) as e:
            logger.warning(
                "A2A turn failed on session %s: %s", sid, e,
            )
            # Partial-then-error: chunks already emitted via
            # `add_artifact(append=True)` stay visible to the client.
            # A2A artifacts are append-only, so FAILED is the
            # right terminal state without rolling back the partial
            # output. Design doc §3.3 / §4.2.
            await updater.failed(
                message=new_text_message(
                    str(e),
                    context_id=task.context_id,
                    task_id=task.id,
                ),
            )
            return
        except Exception as e:  # noqa: BLE001 — boundary
            # Catch-all for anything `developer.send_stream` may surface
            # that isn't a known DeveloperError subclass (KeyError from
            # a backend lookup, OSError during _persist, …). Without
            # this, the SDK's outer producer catches and marks the
            # task FAILED with the raw exception's repr; routing
            # through `updater.failed()` lets us emit a controlled
            # message without leaking tracebacks over the wire.
            logger.exception(
                "A2A turn raised unexpected error on session %s", sid,
            )
            await updater.failed(
                message=new_text_message(
                    f"internal error: {type(e).__name__}",
                    context_id=task.context_id,
                    task_id=task.id,
                ),
            )
            return

        # Terminal artifact frame so the client knows the response is
        # done. `last_chunk=True` with empty parts is the wire signal
        # the SDK's streaming clients use to coalesce the appended
        # chunks into one logical artifact. Same artifact_id as the
        # chunks above so the terminal frame is recognised as their
        # last_chunk marker, not a separate artifact.
        await updater.add_artifact(
            artifact_id=artifact_id,
            parts=[],
            name="developer_response",
            append=True,
            last_chunk=True,
        )
        if long_lived:
            # Phase 5 — yield to INPUT_REQUIRED instead of COMPLETED.
            # `INPUT_REQUIRED` is INTERRUPTED, not terminal (see
            # a2a-sdk's TERMINAL_TASK_STATES vs
            # INTERRUPTED_TASK_STATES). The SDK's ActiveTask stays
            # alive, holds onto the request queue, and dispatches the
            # next message with this `task_id` back into a fresh
            # `execute()` call. That call detects the `is_followup`
            # branch above and continues the conversation under the
            # same Task — true multi-turn, matching the spec's
            # stateful Task model.
            await updater.update_status(
                TaskState.TASK_STATE_INPUT_REQUIRED,
            )
            return
        # One-shot: each A2A Task wraps exactly one Developer turn
        # (see module docstring on the multi-turn pattern). COMPLETED
        # is correct here: this Task is terminal; the next user
        # message will arrive as a fresh Task that finds the same
        # foci Session via context_id.
        await updater.complete()

    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Interrupt an in-flight Developer turn for this Task's
        conversation and emit CANCELED on the wire.

        Resolves the foci Session by `context_id` (NOT by `task.id` —
        the Session id and the A2A task id diverge after the first
        turn; see module docstring) and SIGTERMs the live CLI
        subprocess via `DeveloperAgent.cancel`. The blocked `send()`
        call wakes up with `BackendCancelledError`, which the
        executor's `except` arm above catches WITHOUT re-emitting a
        terminal status — this method already published CANCELED.

        Edge cases:
        - cancel() arrived before any send started ⇒ nothing in
          flight, nothing to kill; emit CANCELED so the client sees
          a clean terminal state regardless.
        - cancel() arrived after send completed ⇒ same: emit CANCELED
          (idempotent against an already-COMPLETED task — the SDK's
          terminal-state guard will keep the wire consistent).
        - The session was never allocated (cancel against an unknown
          context_id) ⇒ same: emit CANCELED, since there's no in-
          flight work to interrupt and no negative outcome to report.
        """
        task = context.current_task
        if task is None:
            # No prior task means cancel arrived before the first
            # SendMessage allocated one; nothing to interrupt. Return
            # silently — the SDK request handler treats this as
            # "no Task to cancel, ack the operation".
            return
        # Read-only lookup: don't allocate a Session as a side effect
        # of resolving the slug, otherwise a cancel against an unknown
        # context_id would leave a phantom Session behind.
        sid: Optional[str] = None
        if task.context_id:
            sid = self.developer.session_for_slug(task.context_id)
        if sid is not None:
            # `cancel()` is sync but quick (lock + signal); still run
            # via to_thread so the SIGTERM grace doesn't block the
            # event loop. Returns True/False — we don't gate the
            # CANCELED status on it; even a False (nothing in flight)
            # should still surface CANCELED so the client sees a
            # terminal state.
            await asyncio.to_thread(self.developer.cancel, sid)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.cancel(
            message=new_text_message(
                "Developer turn cancelled by client.",
                context_id=task.context_id,
                task_id=task.id,
            ),
        )


# ---------------------------------------------------------------------------
# Agent card
# ---------------------------------------------------------------------------


#: Version stamped onto the public agent card. Bump when the skill
#: surface or capability flags change in a way clients care about.
A2A_AGENT_VERSION: str = "0.1.0"


#: Key under which the bearer scheme is registered in the agent card's
#: `security_schemes` map and referenced from `security_requirements`.
#: Lifted to a module constant so the server, the client side, and
#: tests refer to one canonical name without typos drifting them apart.
BEARER_SCHEME_NAME: str = "bearer"

#: Key for the OAuth2 scheme under `security_schemes`. Same role as
#: BEARER_SCHEME_NAME — kept canonical for cross-reference between
#: server, client, and tests.
OAUTH2_SCHEME_NAME: str = "oauth2"

#: Key for the OpenID Connect scheme under `security_schemes`. The
#: spec key is camelCase; we keep the canonical name camelCase so the
#: agent card's serialized JSON matches what conformant clients
#: expect under `securitySchemes.openIdConnect`.
OIDC_SCHEME_NAME: str = "openIdConnect"


def make_agent_card(
    host: str,
    port: int,
    *,
    name: str = "Foci Developer",
    description: Optional[str] = None,
    push_notifications: bool = False,
    require_auth: bool = False,
    oauth2_config: Optional[OAuth2Config] = None,
    oidc_config: Optional[OIDCConfig] = None,
) -> AgentCard:
    """Build the public agent card for this server.

    Kept as a function (not a module-level constant) because the
    URL in `supported_interfaces` depends on the host/port the
    operator binds to. Skill list lives in
    `developer_a2a_skills.DEFAULT_SKILLS`; capability flags reflect
    what this PR actually implements (streaming yes; extended-card no).

    `push_notifications` toggles `capabilities.push_notifications` AND
    has to match whether `build_app` actually wired a sender + config
    store; the SDK's request handler reads this flag to gate
    `tasks/pushNotificationConfig/*` JSON-RPC methods, so a True flag
    without a sender would advertise a feature that doesn't work.
    Default off keeps existing callers bit-identical.

    `require_auth=True` advertises HTTP Bearer auth via
    `security_schemes` + `security_requirements`. The card itself
    is still served unauthenticated (clients need to read it to know
    HOW to authenticate); the JSON-RPC endpoint is what becomes
    gated. Off by default so existing callers (tests, dev-mode 127
    binds) keep their zero-friction setup.

    `oauth2_config` / `oidc_config` add OAuth2 + OpenID Connect to
    the advertisement. Multiple schemes coexist as separate entries
    in `security_requirements` (any-of acceptance — clients pick
    whichever they support). Wiring more than one is the typical
    deployment shape: a static bearer token for ops scripts plus
    OAuth2/OIDC for human users.
    """
    card = AgentCard(
        name=name,
        description=description or (
            "Foci's CLI-backed developer agent. Edits files, runs "
            "Bash (denylisted), drives Foci's coder/git/research "
            "specialists, and can fan out to peer Developers."
        ),
        version=A2A_AGENT_VERSION,
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        capabilities=AgentCapabilities(
            streaming=True,
            push_notifications=push_notifications,
            extended_agent_card=False,
            extensions=[
                # Phase 5 — opt-in long-lived multi-turn Tasks. Clients
                # include this URI in `Message.extensions` on the
                # first SendMessage to request the executor end each
                # turn in `INPUT_REQUIRED` instead of `COMPLETED`,
                # keeping the Task alive for follow-up messages under
                # the same `task_id`. `required=False` is load-bearing:
                # clients ignoring the extension MUST still get a
                # working agent in one-shot mode (the existing
                # PR #456 / Phase 4 behaviour). Design doc §4.1.
                AgentExtension(
                    uri=LONG_LIVED_EXT_URI,
                    description=(
                        "Long-lived multi-turn Tasks. Include this "
                        "URI in Message.extensions on the first "
                        "SendMessage to keep the Task alive across "
                        "turns via INPUT_REQUIRED transitions; "
                        "follow-up messages reuse the same task_id."
                    ),
                    required=False,
                ),
            ],
        ),
        supported_interfaces=[
            AgentInterface(
                protocol_binding="JSONRPC",
                url=f"http://{host}:{port}/",
            ),
        ],
        skills=list(DEFAULT_SKILLS),
    )
    if require_auth:
        # SecurityScheme is a oneof; populating .http_auth_security_scheme
        # selects the HTTP-auth shape. `scheme="bearer"` is what the A2A
        # spec aligns with OpenAPI's HTTP security scheme — a conformant
        # client reads this and knows to send `Authorization: Bearer …`.
        card.security_schemes[BEARER_SCHEME_NAME].http_auth_security_scheme.scheme = (
            "bearer"
        )
        # `security_requirements` is a list of "any of" requirement
        # objects; each requirement's `schemes` map names which
        # registered scheme(s) must be satisfied. One requirement with
        # one scheme = "every endpoint requires a Bearer token".
        sr = card.security_requirements.add()
        sr.schemes[BEARER_SCHEME_NAME].list.extend([])
    if oauth2_config is not None:
        oauth2 = card.security_schemes[OAUTH2_SCHEME_NAME].oauth2_security_scheme
        # Each operator-configured flow URL surfaces as one entry
        # under `flows`. We don't try to advertise every possible
        # flow — only what the operator actually exposes. A client
        # reads the flow it knows how to drive; missing flows mean
        # "not supported here, try another scheme".
        if oauth2_config.authorization_url:
            ac = oauth2.flows.authorization_code
            ac.authorization_url = oauth2_config.authorization_url
            if oauth2_config.token_url:
                ac.token_url = oauth2_config.token_url
            for scope_name, scope_desc in oauth2_config.scopes.items():
                ac.scopes[scope_name] = scope_desc
        elif oauth2_config.token_url:
            # Token-URL only ⇒ client_credentials. The two-leg flow
            # for service-to-service callers — the most common shape
            # for agent-to-agent calls (no human in the loop).
            cc = oauth2.flows.client_credentials
            cc.token_url = oauth2_config.token_url
            for scope_name, scope_desc in oauth2_config.scopes.items():
                cc.scopes[scope_name] = scope_desc
        sr = card.security_requirements.add()
        sr.schemes[OAUTH2_SCHEME_NAME].list.extend(
            sorted(oauth2_config.scopes.keys()),
        )
    if oidc_config is not None:
        oidc = card.security_schemes[OIDC_SCHEME_NAME].open_id_connect_security_scheme
        # The discovery URL goes on the wire verbatim; the client
        # reads it to fetch jwks_uri / token_endpoint / etc.
        oidc.open_id_connect_url = oidc_config.discovery_url
        sr = card.security_requirements.add()
        sr.schemes[OIDC_SCHEME_NAME].list.extend([])
    return card


# ---------------------------------------------------------------------------
# App builder
# ---------------------------------------------------------------------------


def build_app(
    developer: DeveloperAgent,
    *,
    host: str,
    port: int,
    rpc_url: str = "/",
    default_cwd: Optional[str] = None,
    enable_push_notifications: bool = False,
    push_httpx_client: Optional[httpx.AsyncClient] = None,
    push_allow_local: bool = False,
    bearer_token: Optional[str] = None,
    oauth2_config: Optional[OAuth2Config] = None,
    oidc_config: Optional[OIDCConfig] = None,
    oauth_httpx_client: Optional[httpx.AsyncClient] = None,
) -> Starlette:
    """Wire `DeveloperAgent` → executor → request handler → routes →
    Starlette. Returned app is what `uvicorn.run` mounts.

    Split out so tests can mount the app against an `httpx.AsyncClient`
    in-process, without spinning up a real port.

    `default_cwd` is the working directory that newly allocated
    foci Sessions inherit (and therefore the cwd of the spawned
    CLI subprocess). None means "inherit this process's cwd".

    `enable_push_notifications` opts in to webhook-based push
    notifications: the agent card advertises `push_notifications=True`,
    the request handler accepts `tasks/pushNotificationConfig/*`
    JSON-RPC methods (CreateTaskPushNotificationConfig etc.), and a
    `SignedPushNotificationSender` POSTs HMAC-signed payloads to
    registered webhooks on every executor event. Default off keeps
    pre-flag callers bit-identical. Configs are kept in-memory (not
    durable across restarts — matches `InMemoryTaskStore`'s behaviour;
    operators wanting persistence can swap stores in a follow-up).

    `push_httpx_client` lets tests inject an `httpx.AsyncClient` whose
    transport is mounted on a fake-webhook ASGI app, so push deliveries
    are observable without binding a real port. In production we own
    the lifetime: `main()` creates one and closes it on shutdown via
    a Starlette lifespan handler. The production client's transport is
    wrapped with `_SSRFGuardedTransport` (DNS-rebind defense + IP
    pinning); injected clients are used as-is so test-mounted
    `httpx.ASGITransport` keeps routing to the fake webhook.

    `push_allow_local=False` (the default) refuses webhook URLs
    pointing at RFC1918, loopback, link-local, multicast, or
    cloud-metadata IPs. Set True for local development against
    `localhost:port` webhooks.

    `bearer_token` (when set) installs `BearerAuthMiddleware` and
    flips the agent card's `security_schemes` to advertise the
    requirement. None ⇒ no middleware is wired and the card stays
    unauthenticated — back-compat for tests and operators who keep
    the server bound to 127.0.0.1.

    `oauth2_config` / `oidc_config` add OAuth2 / OpenID Connect JWT
    validation alongside (or instead of) the static bearer. The
    middleware tries each configured validator in turn so a server
    can accept BOTH a static token (ops scripts) and JWTs (human
    users) at once.

    `oauth_httpx_client` lets tests inject an `httpx.AsyncClient`
    whose ASGI transport routes JWKS / OIDC discovery fetches to a
    fake IdP. Production allocates one wrapped with
    `_SSRFGuardedTransport` (DNS-rebind defense + IP pinning) so
    a misconfigured discovery URL pointing at RFC1918 / cloud-metadata
    is refused. Closed on Starlette lifespan shutdown so the
    connection pool doesn't leak; injected (test) clients are caller-
    managed and NOT closed by the lifespan.
    """
    agent_card = make_agent_card(
        host, port,
        push_notifications=enable_push_notifications,
        require_auth=bearer_token is not None,
        oauth2_config=oauth2_config,
        oidc_config=oidc_config,
    )
    push_config_store = None
    push_sender = None
    if enable_push_notifications:
        push_config_store = InMemoryPushNotificationConfigStore()
        # Production path: allocate an httpx client whose transport
        # is wrapped with `_SSRFGuardedTransport`. Test path
        # (`push_httpx_client` injected): use as-is, since the
        # injected ASGITransport routes to a fake webhook with no
        # real DNS to defend against. The in-line SSRF check inside
        # `SignedPushNotificationSender._dispatch_notification` runs
        # in BOTH paths, so test coverage of the rejection path is
        # not lost.
        if push_httpx_client is not None:
            client = push_httpx_client
        else:
            client = httpx.AsyncClient(
                transport=_SSRFGuardedTransport(
                    httpx.AsyncHTTPTransport(),
                    allow_local=push_allow_local,
                    error_factory=PushNotificationSSRFError,
                ),
            )
        push_sender = SignedPushNotificationSender(
            httpx_client=client,
            config_store=push_config_store,
            allow_local=push_allow_local,
        )
    handler = DefaultRequestHandler(
        agent_executor=DeveloperAgentExecutor(
            developer, default_cwd=default_cwd,
        ),
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
        push_config_store=push_config_store,
        push_sender=push_sender,
    )
    # OAuth2 / OIDC validator wiring. Allocate the httpx client for
    # JWKS / discovery fetches alongside the validator so the
    # validator and its transport share a lifetime — closed via the
    # lifespan handler below. When `oauth_httpx_client` is injected
    # (test path), reuse it as-is and do NOT close it; the caller
    # owns its lifetime.
    oauth_client_owned: Optional[httpx.AsyncClient] = None
    jwt_validator: Optional[JWTValidator] = None
    oauth_client_for_validator: Optional[httpx.AsyncClient] = None
    needs_oauth_http = (
        (oauth2_config is not None and oauth2_config.jwks_url is not None)
        or oidc_config is not None
    )
    if oauth2_config is not None or oidc_config is not None:
        if needs_oauth_http:
            if oauth_httpx_client is not None:
                oauth_client_for_validator = oauth_httpx_client
            else:
                oauth_client_owned = httpx.AsyncClient(
                    transport=_SSRFGuardedTransport(
                        httpx.AsyncHTTPTransport(),
                        # JWKS / discovery URLs must NOT live in
                        # private ranges in production — that's a
                        # cloud-metadata SSRF / mis-config footgun.
                        # No `--allow-local-oauth-jwks` escape hatch
                        # in this PR (out of scope; tests inject the
                        # client directly).
                        allow_local=False,
                        error_factory=_OAuthHTTPSSRFError,
                    ),
                )
                oauth_client_for_validator = oauth_client_owned
        jwt_validator = build_validator(
            oauth2=oauth2_config,
            oidc=oidc_config,
            http_client=oauth_client_for_validator,
        )

    # Track every httpx client we OWN so the lifespan handler can
    # close them on shutdown. Injected clients (push_httpx_client,
    # oauth_httpx_client) are caller-managed and stay out of this
    # list. Push sender's allocated client is recovered after the
    # `DefaultRequestHandler` is built — the `_find_push_sender`
    # walk happens below.
    owned_httpx_clients: List[httpx.AsyncClient] = []
    if oauth_client_owned is not None:
        owned_httpx_clients.append(oauth_client_owned)

    routes = []
    routes.extend(create_agent_card_routes(agent_card))
    routes.extend(create_jsonrpc_routes(handler, rpc_url))
    middleware = []
    if bearer_token is not None or jwt_validator is not None:
        middleware.append(
            Middleware(
                BearerAuthMiddleware,
                static_token=bearer_token,
                jwt_validator=jwt_validator,
            ),
        )

    @contextlib.asynccontextmanager
    async def lifespan(app_: Starlette) -> AsyncIterator[None]:
        # Starlette 1.0 dropped `add_event_handler`; lifespan is the
        # current pattern. Yield once after startup work (none here),
        # then run shutdown cleanup before returning. Closing each
        # owned httpx client releases its connection pool — important
        # under uvicorn graceful-shutdown so the process doesn't
        # warn about unclosed sockets, and important under tests
        # using ASGITransport so the next test's transport doesn't
        # see a dangling connection.
        try:
            yield
        finally:
            for client in owned_httpx_clients:
                with contextlib.suppress(Exception):
                    await client.aclose()

    app = Starlette(
        routes=routes, middleware=middleware, lifespan=lifespan,
    )
    # Push sender's httpx client (when it allocated one — i.e.,
    # `push_httpx_client` was None) is owned by us too. Reach back
    # into the request handler to find it and add to the cleanup
    # list. This mirrors `_find_push_sender`'s post-build pattern
    # but at the build_app level so `main()` doesn't need its own
    # shutdown wiring.
    if enable_push_notifications and push_httpx_client is None:
        sender = _find_push_sender(app)
        if sender is not None:
            owned_httpx_clients.append(sender._client)
    # Stash the OAuth httpx client on the app for tests that want to
    # assert against it. Naming with an underscore signals internal.
    app.state._foci_oauth_http_client = oauth_client_for_validator
    return app


class _OAuthHTTPSSRFError(RuntimeError):
    """Raised by the SSRF-guarded transport when the OAuth2/OIDC
    httpx client tries to reach a refused URL (RFC1918, loopback,
    cloud-metadata). Surfaces inside the validator as a JWKS-fetch
    failure → 401.
    """


# ---------------------------------------------------------------------------
# Click entrypoint
# ---------------------------------------------------------------------------


def _resolve_bearer_token(
    cli_token: Optional[str],
    env_var: Optional[str],
) -> Optional[str]:
    """Return the bearer token from `--bearer-token` (literal) or
    `--bearer-token-env` (env-var indirection), or None.

    Env-var indirection is preferred operationally because secrets on
    a CLI invocation leak through `ps`, shell history, and process
    accounting. The CLI literal is kept for ergonomic local testing
    only. Refuses both at once so the operator's intent is unambiguous.
    """
    if cli_token and env_var:
        raise click.UsageError(
            "--bearer-token and --bearer-token-env are mutually "
            "exclusive; pick one."
        )
    if cli_token:
        return cli_token
    if env_var:
        token = os.environ.get(env_var)
        if not token:
            raise click.UsageError(
                f"--bearer-token-env {env_var!r} is unset or empty"
            )
        return token
    return None


def _resolve_oauth2_config(
    *,
    issuer: Optional[str],
    audience: Optional[str],
    jwks_url: Optional[str],
    jwks_path: Optional[Path],
    token_url: Optional[str],
    authorization_url: Optional[str],
) -> Optional[OAuth2Config]:
    """Build an `OAuth2Config` from CLI flags.

    Returns None when no OAuth2 flag is set. Raises a click.UsageError
    on inconsistent combinations (jwks-url + jwks-path; missing
    issuer/audience).
    """
    any_oauth_flag = any(
        v is not None
        for v in (
            issuer, audience, jwks_url, jwks_path,
            token_url, authorization_url,
        )
    )
    if not any_oauth_flag:
        return None
    if jwks_url is not None and jwks_path is not None:
        raise click.UsageError(
            "--oauth2-jwks-url and --oauth2-jwks-path are mutually "
            "exclusive; pick one."
        )
    if jwks_url is None and jwks_path is None:
        raise click.UsageError(
            "OAuth2 validation requires --oauth2-jwks-url or "
            "--oauth2-jwks-path."
        )
    if not issuer:
        raise click.UsageError(
            "--oauth2-issuer is required when OAuth2 flags are set."
        )
    if not audience:
        raise click.UsageError(
            "--oauth2-audience is required when OAuth2 flags are set."
        )
    return OAuth2Config(
        issuer=issuer,
        audience=audience,
        jwks_url=jwks_url,
        jwks_path=jwks_path,
        token_url=token_url,
        authorization_url=authorization_url,
    )


def _resolve_oidc_config(
    *,
    discovery_url: Optional[str],
    audience: Optional[str],
) -> Optional[OIDCConfig]:
    """Build an `OIDCConfig` from CLI flags.

    Returns None when no OIDC flag is set. Refuses
    `--oidc-discovery-url` without `--oidc-audience` (the discovery
    doc doesn't carry audience info; we'd validate every JWT against
    the empty string otherwise).
    """
    if discovery_url is None and audience is None:
        return None
    if discovery_url is None:
        raise click.UsageError(
            "--oidc-audience requires --oidc-discovery-url."
        )
    if not audience:
        raise click.UsageError(
            "--oidc-discovery-url requires --oidc-audience."
        )
    return OIDCConfig(
        discovery_url=discovery_url,
        audience=audience,
    )


@click.command()
@click.option(
    "--host",
    default="127.0.0.1",
    show_default=True,
    help=(
        "Bind address. Default 127.0.0.1. Binding to a non-loopback "
        "address (e.g. 0.0.0.0) requires either --bearer-token / "
        "--bearer-token-env or the explicit --allow-no-auth escape "
        "hatch — without auth, anyone reaching the port drives the "
        "Developer."
    ),
)
@click.option(
    "--port",
    default=10001,
    show_default=True,
    type=int,
    help="HTTP port for the A2A endpoint and agent card.",
)
@click.option(
    "--data-dir",
    default="data/developer-a2a",
    show_default=True,
    type=click.Path(path_type=Path),
    help=(
        "DeveloperAgent persistence dir. Sibling to "
        "data/developer/ (PARuntime-dispatched) and "
        "data/developer-sub/ (MCP-spawned peer) so on-disk "
        "trees stay distinct."
    ),
)
@click.option(
    "--cwd",
    default=None,
    type=click.Path(path_type=Path),
    help=(
        "Default working directory for newly allocated foci "
        "Sessions (and therefore the cwd of each spawned CLI "
        "subprocess). The cwd is fixed at Session allocation, so "
        "every turn within one A2A conversation runs from the same "
        "directory. None inherits this process's cwd."
    ),
)
@click.option(
    "--enable-push-notifications",
    is_flag=True,
    default=False,
    show_default=True,
    help=(
        "Advertise + serve A2A push notifications: "
        "tasks/pushNotificationConfig/* JSON-RPC methods accept "
        "client-registered webhooks; the executor POSTs HMAC-SHA256 "
        "signed payloads on every event. Configs are in-memory "
        "(non-durable across restarts). Default off so existing "
        "callers see no behaviour change."
    ),
)
@click.option(
    "--allow-local-push-webhooks",
    is_flag=True,
    default=False,
    show_default=True,
    help=(
        "Relax the SSRF check on registered webhook URLs to allow "
        "loopback / RFC1918 / link-local hosts. Default off — "
        "production should refuse those (cloud-metadata IPs, "
        "internal services). Set for local development against "
        "`localhost:port` webhooks."
    ),
)
@click.option(
    "--bearer-token",
    default=None,
    help=(
        "Literal Bearer token required on every JSON-RPC request "
        "(not on the well-known agent card). Prefer "
        "--bearer-token-env for production — CLI args leak through "
        "`ps` and shell history."
    ),
)
@click.option(
    "--bearer-token-env",
    default=None,
    help=(
        "Name of the env var holding the Bearer token. Read once at "
        "startup. Mutually exclusive with --bearer-token."
    ),
)
@click.option(
    "--allow-no-auth",
    is_flag=True,
    default=False,
    help=(
        "Escape hatch: bind to a non-loopback host without any auth "
        "scheme configured. Off by default — the server refuses to "
        "bind 0.0.0.0 with no bearer/OAuth2/OIDC. Only use for "
        "short-lived local testing on a trusted network."
    ),
)
@click.option(
    "--oauth2-issuer",
    default=None,
    help=(
        "OAuth2 token issuer URL (the `iss` claim the validator "
        "checks every JWT against). Required when --oauth2-jwks-url "
        "or --oauth2-jwks-path is set; comes from --oidc-discovery-url "
        "automatically otherwise."
    ),
)
@click.option(
    "--oauth2-audience",
    default=None,
    help=(
        "OAuth2 audience (`aud` claim) the validator requires on "
        "every JWT. Required when any OAuth2 / OIDC flag is set."
    ),
)
@click.option(
    "--oauth2-jwks-url",
    default=None,
    help=(
        "URL of the OAuth2 issuer's JWKS endpoint. The validator "
        "fetches signing keys from here on demand and caches them "
        "with a 5-min TTL. Mutually exclusive with --oauth2-jwks-path "
        "and --oidc-discovery-url."
    ),
)
@click.option(
    "--oauth2-jwks-path",
    default=None,
    type=click.Path(path_type=Path),
    help=(
        "Path to a static JWKS JSON file (air-gapped / test mode). "
        "Mutually exclusive with --oauth2-jwks-url and "
        "--oidc-discovery-url."
    ),
)
@click.option(
    "--oauth2-token-url",
    default=None,
    help=(
        "OAuth2 token endpoint URL. Advertised on the agent card so "
        "clients know where to obtain a token; not used for "
        "validation. Optional."
    ),
)
@click.option(
    "--oauth2-authorization-url",
    default=None,
    help=(
        "OAuth2 authorization endpoint URL (authorization-code flow). "
        "Advertised on the agent card. Optional — without it the "
        "card advertises the client-credentials flow shape if "
        "--oauth2-token-url is set."
    ),
)
@click.option(
    "--oidc-discovery-url",
    default=None,
    help=(
        "Full URL of an OpenID Connect discovery document (e.g. "
        "https://idp.example.com/.well-known/openid-configuration). "
        "Issuer and JWKS URI are read from the doc. Mutually "
        "exclusive with --oauth2-jwks-url / --oauth2-jwks-path."
    ),
)
@click.option(
    "--oidc-audience",
    default=None,
    help=(
        "Audience the OIDC validator requires on every JWT. Required "
        "when --oidc-discovery-url is set (the discovery doc doesn't "
        "carry audience info)."
    ),
)
def main(
    host: str,
    port: int,
    data_dir: Path,
    cwd: Optional[Path],
    enable_push_notifications: bool,
    allow_local_push_webhooks: bool,
    bearer_token: Optional[str],
    bearer_token_env: Optional[str],
    allow_no_auth: bool,
    oauth2_issuer: Optional[str],
    oauth2_audience: Optional[str],
    oauth2_jwks_url: Optional[str],
    oauth2_jwks_path: Optional[Path],
    oauth2_token_url: Optional[str],
    oauth2_authorization_url: Optional[str],
    oidc_discovery_url: Optional[str],
    oidc_audience: Optional[str],
) -> None:
    """Run the Foci Developer A2A server."""
    logging.basicConfig(level=logging.INFO)
    token = _resolve_bearer_token(bearer_token, bearer_token_env)
    oauth2_cfg = _resolve_oauth2_config(
        issuer=oauth2_issuer,
        audience=oauth2_audience,
        jwks_url=oauth2_jwks_url,
        jwks_path=oauth2_jwks_path,
        token_url=oauth2_token_url,
        authorization_url=oauth2_authorization_url,
    )
    oidc_cfg = _resolve_oidc_config(
        discovery_url=oidc_discovery_url,
        audience=oidc_audience,
    )
    if oauth2_cfg is not None and oidc_cfg is not None:
        raise click.UsageError(
            "OAuth2 and OIDC flags are mutually exclusive — use "
            "OIDC's discovery URL OR explicit OAuth2 flags, not both."
        )
    auth_configured = (
        token is not None or oauth2_cfg is not None or oidc_cfg is not None
    )
    # Refuse-to-bind: non-loopback without ANY auth scheme is a footgun
    # (anyone on the network drives the Developer). The escape hatch
    # exists for CI / local-dev sandboxes; the default is to fail
    # closed. `::1` is IPv6 loopback. `localhost` is allowed as a
    # convenience for IPv4/IPv6-dual-stack dev workflows; operators
    # with a hostile /etc/hosts have already lost the machine.
    if host not in {"127.0.0.1", "::1", "localhost"} and not auth_configured:
        if not allow_no_auth:
            raise click.UsageError(
                f"refusing to bind {host!r} without an auth scheme. "
                f"Set --bearer-token / --bearer-token-env, or "
                f"--oauth2-* / --oidc-discovery-url, or pass "
                f"--allow-no-auth to opt into unauthenticated binding."
            )
        logger.warning(
            "Foci Developer A2A server binding %s WITHOUT auth "
            "(--allow-no-auth). Anyone reaching the port can drive "
            "the Developer.", host,
        )
    developer = DeveloperAgent(data_dir=data_dir)
    default_cwd = str(cwd) if cwd is not None else None
    # `build_app` now owns the lifespan wiring for any httpx clients
    # it allocates (OAuth2 JWKS / OIDC discovery + push-notification
    # sender). `main()` just runs the resulting app.
    app = build_app(
        developer,
        host=host,
        port=port,
        default_cwd=default_cwd,
        enable_push_notifications=enable_push_notifications,
        push_allow_local=allow_local_push_webhooks,
        bearer_token=token,
        oauth2_config=oauth2_cfg,
        oidc_config=oidc_cfg,
    )
    auth_modes = []
    if token is not None:
        auth_modes.append("bearer")
    if oauth2_cfg is not None:
        auth_modes.append("oauth2")
    if oidc_cfg is not None:
        auth_modes.append("oidc")
    logger.info(
        "Foci Developer A2A server listening on http://%s:%d "
        "(agent card at /.well-known/agent-card.json) "
        "default_cwd=%s push_notifications=%s allow_local=%s "
        "auth=%s",
        host, port, default_cwd or "<inherit>",
        enable_push_notifications, allow_local_push_webhooks,
        "+".join(auth_modes) if auth_modes else "none",
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


def _find_push_sender(
    app: Starlette,
) -> Optional[SignedPushNotificationSender]:
    """Reach back into the SDK's request handler via the JSON-RPC
    dispatcher to recover the push sender we allocated inside
    `build_app`. Used by `main()` to bind the production httpx
    client's `aclose` to Starlette's shutdown event without
    refactoring `build_app`'s signature.
    """
    for route in app.routes:
        endpoint = getattr(route, "endpoint", None)
        if endpoint is None:
            continue
        dispatcher = getattr(endpoint, "__self__", None)
        if dispatcher is None:
            continue
        handler = getattr(dispatcher, "request_handler", None)
        if handler is None:
            continue
        sender = getattr(handler, "_push_sender", None)
        if isinstance(sender, SignedPushNotificationSender):
            return sender
    return None


if __name__ == "__main__":
    main()
