// cube-controls.js — Mouse drag, keyboard, animation queue, face rotation
// Depends on: cube-renderer.js (cubeGroup, renderer, theta, phi, updateCamera)
// Depends on: cube-solver.js (onMoveApplied)

// --- Face rotation (instant, used by animation system) ---
function rotateFace(axis, layer, direction) {
  var axisVec = new THREE.Vector3();
  axisVec[axis] = 1;
  var angle = direction * Math.PI / 2;
  for (var i = 0; i < cubeGroup.children.length; i++) {
    var cubie = cubeGroup.children[i];
    if (Math.round(cubie.position[axis]) === layer) {
      cubie.position.applyAxisAngle(axisVec, angle);
      cubie.position.x = Math.round(cubie.position.x);
      cubie.position.y = Math.round(cubie.position.y);
      cubie.position.z = Math.round(cubie.position.z);
      var q = new THREE.Quaternion();
      q.setFromAxisAngle(axisVec, angle);
      cubie.quaternion.premultiply(q);
    }
  }
}

// --- Animation queue ---
var animQueue = [];
var animating = false;
var animDuration = 200;
var animAxis, animLayer, animDir, animCubies, animAxisVec, animStartTime;
var animOnComplete = null;

function queueMove(axis, layer, dir) {
  animQueue.push({ axis: axis, layer: layer, dir: dir });
}

function startNextAnim() {
  if (animQueue.length === 0) {
    animating = false;
    setButtons(true);
    if (animOnComplete) { var cb = animOnComplete; animOnComplete = null; cb(); }
    return;
  }
  var move = animQueue.shift();
  animAxis = move.axis;
  animLayer = move.layer;
  animDir = move.dir;
  animAxisVec = new THREE.Vector3();
  animAxisVec[animAxis] = 1;
  animCubies = [];
  for (var i = 0; i < cubeGroup.children.length; i++) {
    var c = cubeGroup.children[i];
    if (Math.round(c.position[animAxis]) === animLayer) {
      animCubies.push({
        mesh: c,
        startPos: c.position.clone(),
        startQuat: c.quaternion.clone()
      });
    }
  }
  animStartTime = performance.now();
  animating = true;
}

function tickAnimation(now) {
  if (!animating || animCubies.length === 0) return;
  var elapsed = now - animStartTime;
  var t = Math.min(elapsed / animDuration, 1);
  t = t * t * (3 - 2 * t); // smoothstep ease
  var angle = animDir * Math.PI / 2 * t;
  for (var i = 0; i < animCubies.length; i++) {
    var ac = animCubies[i];
    ac.mesh.position.copy(ac.startPos);
    ac.mesh.quaternion.copy(ac.startQuat);
    ac.mesh.position.applyAxisAngle(animAxisVec, angle);
    var q = new THREE.Quaternion();
    q.setFromAxisAngle(animAxisVec, angle);
    ac.mesh.quaternion.premultiply(q);
  }
  if (elapsed >= animDuration) {
    // Snap to final state
    var finalAngle = animDir * Math.PI / 2;
    for (var i = 0; i < animCubies.length; i++) {
      var ac = animCubies[i];
      ac.mesh.position.copy(ac.startPos);
      ac.mesh.quaternion.copy(ac.startQuat);
      ac.mesh.position.applyAxisAngle(animAxisVec, finalAngle);
      ac.mesh.position.x = Math.round(ac.mesh.position.x);
      ac.mesh.position.y = Math.round(ac.mesh.position.y);
      ac.mesh.position.z = Math.round(ac.mesh.position.z);
      var qq = new THREE.Quaternion();
      qq.setFromAxisAngle(animAxisVec, finalAngle);
      ac.mesh.quaternion.premultiply(qq);
    }
    animating = false;
    startNextAnim();
  }
}

// --- Mouse drag for camera orbit ---
var isDragging = false, prevMX = 0, prevMY = 0;
renderer.domElement.addEventListener('mousedown', function(e) {
  isDragging = true; prevMX = e.clientX; prevMY = e.clientY;
});
window.addEventListener('mousemove', function(e) {
  if (!isDragging) return;
  theta += (e.clientX - prevMX) * 0.01;
  phi -= (e.clientY - prevMY) * 0.01;
  phi = Math.max(0.1, Math.min(Math.PI - 0.1, phi));
  prevMX = e.clientX; prevMY = e.clientY;
  updateCamera();
});
window.addEventListener('mouseup', function() { isDragging = false; });

// --- Keyboard controls ---
// U=clockwise from above, Shift+U=CCW. Same pattern for R/F/D/L/B.
document.addEventListener('keydown', function(e) {
  if (animating) return;
  var dir = e.shiftKey ? -1 : 1;
  // Standard notation: face key = CW when looking at that face from outside
  // direction=-1 in my system = CW from positive axis direction
  var moveMap = {
    'u': ['y',  1, -dir],
    'd': ['y', -1,  dir],
    'r': ['x',  1, -dir],
    'l': ['x', -1,  dir],
    'f': ['z',  1, -dir],
    'b': ['z', -1,  dir]
  };
  var key = e.key.toLowerCase();
  if (moveMap[key]) {
    var mv = moveMap[key];
    // Notify solver of the move
    if (typeof onMoveApplied === 'function') {
      onMoveApplied(mv[0], mv[1], mv[2]);
    }
    animDuration = 200;
    queueMove(mv[0], mv[1], mv[2]);
    if (!animating) startNextAnim();
  }
});

// --- UI helpers ---
var statusEl, moveCountEl;

function setButtons(enabled) {
  document.getElementById('scramble-btn').disabled = !enabled;
  document.getElementById('solve-btn').disabled = !enabled;
}

function setStatus(text) {
  if (!statusEl) statusEl = document.getElementById('status');
  if (statusEl) statusEl.textContent = text;
}

function setMoveCount(n) {
  if (!moveCountEl) moveCountEl = document.getElementById('move-count');
  if (moveCountEl) moveCountEl.textContent = n > 0 ? n + ' moves' : '';
}

// --- Render loop ---
function animate(now) {
  requestAnimationFrame(animate);
  tickAnimation(now);
  renderer.render(scene, camera);
}
animate(performance.now());
