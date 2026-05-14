# Configuring Grok with the Foci Connector

## Quick Configuration

1. Copy `config/grok_connector.yaml` and customize.
2. Set environment variables if needed:
   ```bash
   export GROK_CONNECTOR_REPO_PATH=/path/to/your/foci
   export GROK_CONNECTOR_RISK_LOW=3
   ```

## Programmatic Use
```python
from tools.grok_connector_config import GrokConnectorConfig
config = GrokConnectorConfig()

gc = GrokConnector(
    repo_path=config.get("repo_path"),
    risk_thresholds=config.get("risk_thresholds")
)
```

## Recommended Settings for Production
- Use strict `allowed_repos`
- Keep risk thresholds conservative
- Enable all safety features

Now fully configured for use inside Grok.
