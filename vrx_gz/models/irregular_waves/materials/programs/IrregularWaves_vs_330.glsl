// Water surface of an irregular sea: the sum of the linear wave components
// that also move the vessels (vrx::Wavefield).
//
// The mesh is a square grid, fine in the middle and coarse at the rim. It
// follows the camera, so the surface is resolved where it is seen up close.
// uv0.x holds the local grid spacing: waves too short for it are faded out.

#version 330

#define MAX_WAVES 128

in vec4 vertex;
in vec4 uv0;

uniform mat4 worldviewproj_matrix;
uniform vec3 camera_position_object_space;
uniform float rescale;
uniform vec2 bumpScale;
uniform vec2 bumpSpeed;
uniform float t;
uniform float tau;
uniform int Nwaves;
// Wavenumber x, wavenumber y, angular frequency, phase
uniform vec4 waveVector[MAX_WAVES];
// Amplitude in x
uniform vec4 waveAmplitude[MAX_WAVES];

// As expected by GerstnerWaves_fs_330.glsl
out block
{
  mat3 rotMatrix;
  vec3 eyeVec;
  vec2 bumpCoord;
} outVs;

out gl_PerVertex
{
  vec4 gl_Position;
};

void main()
{
  // Move the grid in whole cells of its fine part: its vertices then stay at
  // fixed positions on the water.
  const float cell = 0.5;
  vec4 P = vertex;
  P.xy += round(camera_position_object_space.xy / cell) * cell;

  float ramp = 1.0 - exp(-t / tau);
  vec2 slope = vec2(0.0);
  for (int i = 0; i < Nwaves; ++i)
  {
    vec2 k = waveVector[i].xy;
    float theta = dot(k, P.xy) - waveVector[i].z * t + waveVector[i].w;
    float wavelength = 6.2831853 / length(k);
    float a = ramp * waveAmplitude[i].x *
      smoothstep(2.0, 4.0, wavelength / uv0.x);
    P.z += a * cos(theta);
    slope -= a * k * sin(theta);
  }

  // Tangent space of the surface, with the bump map rescaled
  vec3 B = normalize(vec3(1.0, 0.0, slope.x)) * rescale;
  vec3 T = normalize(vec3(0.0, 1.0, slope.y)) * rescale;
  vec3 N = normalize(vec3(-slope, 1.0));
  outVs.rotMatrix = mat3(B, T, N);

  gl_Position = worldviewproj_matrix * P;
  outVs.bumpCoord = P.xy * bumpScale + t * bumpSpeed;
  outVs.eyeVec = P.xyz - camera_position_object_space;
}
