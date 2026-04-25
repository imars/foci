// Rubik's Cube solver wrapper using cubejs library
// Exposes createShadowCube, applyMove, solve functions on window.rubikSolver

(function(){
  // Ensure Cube library is loaded (cube.js) before initializing
  if (typeof Cube === 'undefined') {
    console.error('Cube library not loaded');
    return;
  }

  // Initialize pruning tables once
  Cube.initSolver();

  const createShadowCube = function(){
    return new Cube();
  };

  const applyMove = function(cube, moveStr){
    if (!cube || typeof cube.move !== 'function') return;
    cube.move(moveStr);
  };

  const solve = function(cube){
    if (!cube || typeof cube.solve !== 'function') return '';
    return cube.solve();
  };

  // Export to global namespace
  window.rubikSolver = {
    createShadowCube: createShadowCube,
    applyMove: applyMove,
    solve: solve
  };
})();
