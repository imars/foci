// cube-solver.js — Kociemba solver integration via cubejs
// Depends on: cubejs (Cube global), cube-controls.js (queueMove, startNextAnim, etc.)

// --- Move mapping: my (axis, layer, dir) ↔ standard notation ---
// direction=1 → +π/2 → CCW from positive axis (right-hand rule)
// Standard moves (U,R,F) are CW from positive axis = direction=-1

// Standard move → rotateFace args
var MOVE_TO_ROTATE = {
  'U':  ['y',  1, -1], "U'": ['y',  1,  1], 'U2': ['y',  1, -1],
  'R':  ['x',  1, -1], "R'": ['x',  1,  1], 'R2': ['x',  1, -1],
  'F':  ['z',  1, -1], "F'": ['z',  1,  1], 'F2': ['z',  1, -1],
  'D':  ['y', -1,  1], "D'": ['y', -1, -1], 'D2': ['y', -1,  1],
  'L':  ['x', -1,  1], "L'": ['x', -1, -1], 'L2': ['x', -1,  1],
  'B':  ['z', -1,  1], "B'": ['z', -1, -1], 'B2': ['z', -1,  1]
};

// rotateFace args → standard move string
function rotateToMove(axis, layer, dir) {
  if (axis === 'y' && layer ===  1 && dir === -1) return 'U';
  if (axis === 'y' && layer ===  1 && dir ===  1) return "U'";
  if (axis === 'y' && layer === -1 && dir ===  1) return 'D';
  if (axis === 'y' && layer === -1 && dir === -1) return "D'";
  if (axis === 'x' && layer ===  1 && dir === -1) return 'R';
  if (axis === 'x' && layer ===  1 && dir ===  1) return "R'";
  if (axis === 'x' && layer === -1 && dir ===  1) return 'L';
  if (axis === 'x' && layer === -1 && dir === -1) return "L'";
  if (axis === 'z' && layer ===  1 && dir === -1) return 'F';
  if (axis === 'z' && layer ===  1 && dir ===  1) return "F'";
  if (axis === 'z' && layer === -1 && dir ===  1) return 'B';
  if (axis === 'z' && layer === -1 && dir === -1) return "B'";
  return null; // middle layer — not tracked
}

// --- Shadow cube state (kept in sync with 3D cube) ---
var shadowCube = null;
var solverReady = false;

function initSolver() {
  if (typeof Cube === 'undefined') {
    setStatus('Solver library failed to load');
    return;
  }
  setStatus('Initializing solver...');
  // initSolver builds pruning tables — can take a few seconds
  setTimeout(function() {
    try {
      Cube.initSolver();
      shadowCube = new Cube();
      solverReady = true;
      setStatus('Ready');
      setTimeout(function() { setStatus(''); }, 1500);
    } catch (e) {
      setStatus('Solver init failed: ' + e.message);
    }
  }, 100);
}

// Called by controls when a move is applied (keyboard or programmatic)
function onMoveApplied(axis, layer, dir) {
  if (!shadowCube) return;
  var moveStr = rotateToMove(axis, layer, dir);
  if (moveStr) {
    shadowCube.move(moveStr);
  }
}

// --- Scramble (animated, face layers only) ---
var AXES = ['x', 'y', 'z'];
var LAYERS = [-1, 1]; // face layers only (no middle — cubejs can't track those)
var DIRS = [1, -1];

function startScramble() {
  setButtons(false);
  setStatus('Scrambling...');
  animQueue = [];
  animDuration = 100;

  // Reset shadow cube
  if (shadowCube) shadowCube = new Cube();

  for (var i = 0; i < 20; i++) {
    var a = AXES[Math.floor(Math.random() * 3)];
    var l = LAYERS[Math.floor(Math.random() * 2)];
    var d = DIRS[Math.floor(Math.random() * 2)];
    queueMove(a, l, d);
    // Track in shadow cube
    var moveStr = rotateToMove(a, l, d);
    if (moveStr && shadowCube) shadowCube.move(moveStr);
  }

  animOnComplete = function() {
    setStatus('');
    animDuration = 200;
  };
  startNextAnim();
}

// --- Solve (real Kociemba solver) ---
function startSolve() {
  if (animating) return;
  if (!solverReady || !shadowCube) {
    setStatus('Solver not ready');
    return;
  }
  if (shadowCube.isSolved()) {
    setStatus('Already solved!');
    setTimeout(function() { setStatus(''); }, 1500);
    return;
  }

  setButtons(false);
  setStatus('AI Solving...');

  // Run solver (can take a moment for complex states)
  setTimeout(function() {
    try {
      var solution = shadowCube.solve();
      if (!solution || solution.trim() === '') {
        setStatus('No solution found');
        setButtons(true);
        return;
      }

      var moves = solution.trim().split(/\s+/);
      setStatus('AI Solving... (' + moves.length + ' moves)');
      setMoveCount(moves.length);
      animQueue = [];
      animDuration = 150;

      for (var i = 0; i < moves.length; i++) {
        var m = moves[i];
        var args = MOVE_TO_ROTATE[m];
        if (args) {
          queueMove(args[0], args[1], args[2]);
          // For double moves (U2, R2, etc.), queue twice
          if (m.indexOf('2') !== -1) {
            queueMove(args[0], args[1], args[2]);
          }
        }
      }

      animOnComplete = function() {
        // Reset shadow to solved
        shadowCube = new Cube();
        animDuration = 200;
        setStatus('Solved!');
        setTimeout(function() { setStatus(''); setMoveCount(0); }, 2000);
      };
      startNextAnim();

    } catch (e) {
      setStatus('Solve error: ' + e.message);
      setButtons(true);
    }
  }, 50);
}

// Initialize solver on page load
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initSolver);
} else {
  initSolver();
}
