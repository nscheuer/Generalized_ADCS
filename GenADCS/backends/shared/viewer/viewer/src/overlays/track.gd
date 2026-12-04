extends "res://src/overlays/overlay.gd"
## Orbit track (GCRS path) or ground track (sub-satellite path fixed on the
## rotating Earth). Not attached to the spacecraft.
##
## Coarse simulation intervals are uploaded once to a float32 RGBA data texture
## (`seg_tex`) and evaluated on the GPU via a MultiMesh of `SUBSEGS`-segment
## line strips: cubic Hermite for orbit tracks (with float64 anchor subtraction
## on CPU) and spherical slerp at `R_EARTH + 3000 m` for ground tracks.

const R_EARTH := 6378137.0
const GROUND_ALT_M := 3000.0
const ANCHOR_RATIO := 1000.0  ## rebuild / shift anchor when |spacecraft - anchor| > this x camera distance
const SUBSEGS := 32           ## GPU curve subdivisions per coarse log interval
const TEX_COLS := 1024        ## segments per texture row (4 RGBA texels per segment -> 4096 px wide)
const MAX_TEX_ROWS := 16384   ## up to ~16.7M coarse segments

var multimesh := MultiMesh.new()
var mat := ShaderMaterial.new()
var mesh_node: MultiMeshInstance3D
var seg_image: Image
var seg_tex: ImageTexture
var ground := false
var _anchor := PackedFloat64Array()  ## GCRS (orbit) or ITRS (ground) metres
var _t_ref := 0.0
var _chunk := Vector2(INF, -INF)  ## time span the texture covers
var _built_rows := 0
var _built_segs := 0


func _build_unit_strip() -> ArrayMesh:
	var verts := PackedVector3Array()
	verts.resize(SUBSEGS + 1)
	for j in SUBSEGS + 1:
		verts[j] = Vector3(float(j) / float(SUBSEGS), 0.0, 0.0)
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	var m := ArrayMesh.new()
	m.add_surface_from_arrays(Mesh.PRIMITIVE_LINE_STRIP, arrays)
	return m


func configure(descriptor: Dictionary, scene_desc: Dictionary) -> void:
	super.configure(descriptor, scene_desc)
	ground = String(desc.get("track", "orbit")) == "ground"
	var c := color_of(desc.get("color"), Color.LIGHT_BLUE)
	mat.shader = preload("res://shaders/track.gdshader")
	mat.set_shader_parameter("color", Vector3(c.r, c.g, c.b))
	mat.set_shader_parameter("is_ground", ground)
	mat.set_shader_parameter("ground_radius", R_EARTH + GROUND_ALT_M)

	multimesh.transform_format = MultiMesh.TRANSFORM_3D
	multimesh.use_colors = false
	multimesh.use_custom_data = false
	multimesh.mesh = _build_unit_strip()

	mesh_node = MultiMeshInstance3D.new()
	mesh_node.multimesh = multimesh
	mesh_node.material_override = mat
	mesh_node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mesh_node.custom_aabb = AABB(Vector3.ONE * -1.0e12, Vector3.ONE * 2.0e12)
	add_child(mesh_node)


func _itrs_unit_at(store: RefCounted, k: int) -> PackedFloat64Array:
	var r := D.scale(store.get_row("r_sc", k), 1000.0)
	var q: PackedFloat64Array = store.get_row("q_itrs_gcrs", k)
	var qn := sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
	var qu := PackedFloat64Array([q[0] / qn, q[1] / qn, q[2] / qn, q[3] / qn])
	return D.unit(D.mat_vec(D.rot_mat(qu), r))


func _ensure_identity_instances(n_segs: int) -> void:
	if n_segs == _built_segs:
		return
	var buf := PackedFloat32Array()
	buf.resize(n_segs * 12)
	for i in n_segs:
		var b := i * 12
		buf[b] = 1.0
		buf[b + 5] = 1.0
		buf[b + 10] = 1.0
	multimesh.instance_count = n_segs
	multimesh.buffer = buf
	_built_segs = n_segs


func _rebuild(store: RefCounted, t: float, anchor: PackedFloat64Array) -> void:
	var k0 := 0
	var k1: int = store.n_rows - 1
	var max_segs := TEX_COLS * MAX_TEX_ROWS
	var stride := maxi(1, ceili(float(k1 - k0) / float(max_segs)))

	var indices := PackedInt32Array()
	var k := k0
	while k < k1:
		indices.append(k)
		k = mini(k + stride, k1)
	indices.append(k1)

	var n_segs := indices.size() - 1
	if n_segs < 1:
		return

	_anchor = anchor
	_t_ref = t

	var tex_w := TEX_COLS * 4
	var tex_h := ceili(float(n_segs) / float(TEX_COLS))
	var data := PackedFloat32Array()
	data.resize(tex_w * tex_h * 4)

	var has_v: bool = store.has("v_sc") and not ground
	if ground:
		var u_prev := _itrs_unit_at(store, indices[0])
		var t_prev: float = store.t(indices[0])
		for i in n_segs:
			var idx1: int = indices[i + 1]
			var u_next := _itrs_unit_at(store, idx1)
			var t_next: float = store.t(idx1)
			var base := ((i >> 10) * tex_w + (i & 1023) * 4) * 4
			data[base + 0] = u_prev[0]
			data[base + 1] = u_prev[1]
			data[base + 2] = u_prev[2]
			data[base + 3] = t_prev - _t_ref
			data[base + 4] = u_next[0]
			data[base + 5] = u_next[1]
			data[base + 6] = u_next[2]
			data[base + 7] = t_next - _t_ref
			u_prev = u_next
			t_prev = t_next
	else:
		var r_prev := D.scale(store.get_row("r_sc", indices[0]), 1000.0)
		var v_prev := D.scale(store.get_row("v_sc", indices[0]), 1000.0) if has_v else PackedFloat64Array()
		var t_prev: float = store.t(indices[0])
		var p_prev := Vector3(r_prev[0] - anchor[0], r_prev[1] - anchor[1], r_prev[2] - anchor[2])
		for i in n_segs:
			var idx1: int = indices[i + 1]
			var r_next := D.scale(store.get_row("r_sc", idx1), 1000.0)
			var v_next := D.scale(store.get_row("v_sc", idx1), 1000.0) if has_v else PackedFloat64Array()
			var t_next: float = store.t(idx1)
			var p_next := Vector3(r_next[0] - anchor[0], r_next[1] - anchor[1], r_next[2] - anchor[2])
			var h := t_next - t_prev
			var use_h := has_v and h > 0.0 and D.is_finite_vec(v_prev) and D.is_finite_vec(v_next) \
				and (D.norm(v_prev) > 0.0 or D.norm(v_next) > 0.0)
			var hv0 := Vector3(v_prev[0] * h, v_prev[1] * h, v_prev[2] * h) if use_h else (p_next - p_prev)
			var hv1 := Vector3(v_next[0] * h, v_next[1] * h, v_next[2] * h) if use_h else (p_next - p_prev)

			var base := ((i >> 10) * tex_w + (i & 1023) * 4) * 4
			data[base + 0] = p_prev.x
			data[base + 1] = p_prev.y
			data[base + 2] = p_prev.z
			data[base + 3] = t_prev - _t_ref
			data[base + 4] = p_next.x
			data[base + 5] = p_next.y
			data[base + 6] = p_next.z
			data[base + 7] = t_next - _t_ref
			data[base + 8] = hv0.x
			data[base + 9] = hv0.y
			data[base + 10] = hv0.z
			data[base + 12] = hv1.x
			data[base + 13] = hv1.y
			data[base + 14] = hv1.z

			p_prev = p_next
			v_prev = v_next
			t_prev = t_next

	seg_image = Image.create_from_data(tex_w, tex_h, false, Image.FORMAT_RGBAF, data.to_byte_array())
	if seg_tex == null or seg_tex.get_width() != tex_w or seg_tex.get_height() != tex_h:
		seg_tex = ImageTexture.create_from_image(seg_image)
		mat.set_shader_parameter("seg_tex", seg_tex)
	else:
		seg_tex.update(seg_image)

	_ensure_identity_instances(n_segs)
	_chunk = Vector2(store.t(k0), store.t(k1))
	_built_rows = store.n_rows


func update(ctx: Dictionary) -> void:
	var store: RefCounted = ctx["store"]
	if store.n_rows < 2 or not store.has("r_sc"):
		return
	var t: float = ctx["t"]
	var f: Dictionary = ctx["frame"]
	var cam: PackedFloat64Array = ctx["cam_pos"]
	var r_now := D.rot_mat(f["q_itrs_gcrs"]) if ground else PackedFloat64Array()
	var here: PackedFloat64Array = f["r_sc"]
	if ground:
		here = D.scale(D.unit(D.mat_vec(r_now, here)), R_EARTH + GROUND_ALT_M)
	var here_gcrs := D.mat_t_vec(r_now, here) if ground else here
	var rows_stale: bool = _anchor.is_empty() or store.n_rows > _built_rows
	var anchor_stale: bool = not _anchor.is_empty() \
		and D.norm(D.sub(here, _anchor)) > ANCHOR_RATIO * D.norm(D.sub(here_gcrs, cam))
	if rows_stale or (anchor_stale and not ground):
		_rebuild(store, t, here)
	elif anchor_stale and ground:
		_anchor = here
	if ground:
		mat.set_shader_parameter("anchor_pos", Vector3(_anchor[0], _anchor[1], _anchor[2]))
	var m := D.transpose(r_now) if ground else PackedFloat64Array([1, 0, 0, 0, 1, 0, 0, 0, 1])
	var k: float = ctx["world"].info.get("k_earth", 1.0)
	var anchor_gcrs := D.mat_vec(m, _anchor)
	mesh_node.transform = Transform3D(D.basis_from(m).scaled(Vector3.ONE * k), D.to_godot(D.scale(D.sub(anchor_gcrs, cam), k)))
	mat.set_shader_parameter("t0", -1.0e30)
	mat.set_shader_parameter("t1", 1.0e30)
	mat.set_shader_parameter("gap0", 1.0e30)
	mat.set_shader_parameter("gap1", -1.0e30)
	info = {"k": k, "chunk": [_chunk.x, _chunk.y], "anchor_t": _t_ref, "segs": _built_segs, "subsegs": SUBSEGS}
