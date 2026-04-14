// cube-renderer.js — Three.js scene, cubies, camera, materials
// Exports: scene, camera, renderer, cubeGroup, updateCamera, theta, phi

var scene = new THREE.Scene();
var camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
var renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setClearColor(0x1a1a2e);
document.body.appendChild(renderer.domElement);

// Lights
scene.add(new THREE.AmbientLight(0x404040));
var dirLight = new THREE.DirectionalLight(0xffffff, 0.9);
dirLight.position.set(5, 10, 7);
scene.add(dirLight);

// Cube group (never rotate this for camera — orbit camera instead)
var cubeGroup = new THREE.Group();
scene.add(cubeGroup);

// Face color map: [+x, -x, +y, -y, +z, -z]
var FACE_COLORS = [0xff0000, 0xff8c00, 0xffffff, 0xffff00, 0x00ff00, 0x0000ff];
var BLACK = 0x111111;

// Create 26 cubies with per-cubie materials
for (var x = -1; x <= 1; x++) {
  for (var y = -1; y <= 1; y++) {
    for (var z = -1; z <= 1; z++) {
      if (x === 0 && y === 0 && z === 0) continue;
      var mats = [
        new THREE.MeshLambertMaterial({ color: x ===  1 ? FACE_COLORS[0] : BLACK }),
        new THREE.MeshLambertMaterial({ color: x === -1 ? FACE_COLORS[1] : BLACK }),
        new THREE.MeshLambertMaterial({ color: y ===  1 ? FACE_COLORS[2] : BLACK }),
        new THREE.MeshLambertMaterial({ color: y === -1 ? FACE_COLORS[3] : BLACK }),
        new THREE.MeshLambertMaterial({ color: z ===  1 ? FACE_COLORS[4] : BLACK }),
        new THREE.MeshLambertMaterial({ color: z === -1 ? FACE_COLORS[5] : BLACK })
      ];
      var geom = new THREE.BoxGeometry(0.9, 0.9, 0.9);
      var cubie = new THREE.Mesh(geom, mats);
      cubie.position.set(x, y, z);
      cubie.userData.initialPosition = cubie.position.clone();
      cubie.userData.initialQuaternion = cubie.quaternion.clone();
      cubeGroup.add(cubie);
    }
  }
}

// Camera orbit (spherical coordinates)
var theta = 0.8, phi = 1.0, radius = 7;

function updateCamera() {
  camera.position.set(
    radius * Math.sin(phi) * Math.sin(theta),
    radius * Math.cos(phi),
    radius * Math.sin(phi) * Math.cos(theta)
  );
  camera.lookAt(cubeGroup.position);
}
updateCamera();

// Resize handler
window.addEventListener('resize', function() {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
