// Lightweight procedural white cold-gas thruster plume.
// Uses vertex-position axial coordinate (0 at nozzle, 1 at tail) and Fresnel
// edge falloff so a single low-poly cone renders as soft flowing gas.
shader_type spatial;
render_mode unshaded, cull_disabled, depth_draw_never;

uniform vec3 core_color = vec3(1.0, 1.0, 1.0);
uniform vec3 outer_color = vec3(0.82, 0.92, 1.0);
uniform float intensity = 0.9;

varying float axial;
varying float angle;

void vertex() {
	axial = clamp(VERTEX.y + 0.5, 0.0, 1.0);
	angle = atan(VERTEX.z, VERTEX.x);
}

void fragment() {
	// Soft edges via view-normal alignment so the cone never looks sharp.
	float edge = pow(clamp(abs(dot(normalize(NORMAL), normalize(VIEW))), 0.0, 1.0), 1.4);
	// Fade out along the exhaust axis.
	float length_fade = pow(1.0 - axial, 1.7);
	// Lightweight flowing gas wisps (two trig ops, no texture reads).
	float wisp = 0.82 + 0.18 * sin(axial * 14.0 - TIME * 22.0 + sin(angle * 3.0 + TIME * 5.0));
	float core = pow(1.0 - axial, 3.0) * edge;

	ALBEDO = mix(outer_color, core_color, core);
	ALPHA = clamp(edge * length_fade * wisp * intensity, 0.0, 1.0);
}
