// Orbit / ground track line: GPU-evaluated curve segments (cubic Hermite for
// orbit, spherical slerp for ground), clipped to [t0, t1] (per-vertex time in
// vt, seconds relative to the mesh's reference time).
shader_type spatial;
render_mode unshaded, cull_disabled;

uniform vec3 color = vec3(1.0);
uniform float t0 = -1e30;
uniform float t1 = 1e30;
uniform float gap0 = 1e30;
uniform float gap1 = -1e30;

uniform sampler2D seg_tex : filter_nearest, repeat_disable;
uniform bool is_ground = false;
uniform float ground_radius = 6381137.0;
uniform vec3 anchor_pos = vec3(0.0);

varying float vt;

void vertex() {
	int idx = INSTANCE_ID;
	int sx = (idx & 1023) * 4;
	int sy = idx >> 10;
	vec4 d0 = texelFetch(seg_tex, ivec2(sx + 0, sy), 0);
	vec4 d1 = texelFetch(seg_tex, ivec2(sx + 1, sy), 0);
	float s = VERTEX.x;
	vt = mix(d0.w, d1.w, s);

	if (is_ground) {
		float d = clamp(dot(d0.xyz, d1.xyz), -1.0, 1.0);
		float th = acos(d);
		vec3 u = (th < 1e-4)
			? normalize(mix(d0.xyz, d1.xyz, s))
			: (sin((1.0 - s) * th) * d0.xyz + sin(s * th) * d1.xyz) / sin(th);
		VERTEX = u * ground_radius - anchor_pos;
	} else {
		vec4 d2 = texelFetch(seg_tex, ivec2(sx + 2, sy), 0);
		vec4 d3 = texelFetch(seg_tex, ivec2(sx + 3, sy), 0);
		float s2 = s * s;
		float s3 = s2 * s;
		float h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
		float h10 = s3 - 2.0 * s2 + s;
		float h01 = -2.0 * s3 + 3.0 * s2;
		float h11 = s3 - s2;
		VERTEX = h00 * d0.xyz + h10 * d2.xyz + h01 * d1.xyz + h11 * d3.xyz;
	}
}

void fragment() {
	if (vt < t0 || vt > t1 || (vt >= gap0 && vt <= gap1)) {
		discard;
	}
	ALBEDO = color;
}
