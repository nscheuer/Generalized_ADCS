extends "res://src/overlays/overlay.gd"
## Principal inertia ellipsoid anchored at com_body_m.
## Semi-axes are proportional to 1 / sqrt(I_k), normalized to spacecraft scale.

var _root: Node3D
var _semi := Vector3.ONE


func configure(descriptor: Dictionary, scene_desc: Dictionary) -> void:
	super.configure(descriptor, scene_desc)
	var sc: Dictionary = scene_desc.get("spacecraft", {})
	var c: Array = sc.get("com_body_m", [0.0, 0.0, 0.0])
	var com := Vector3(float(c[0]), float(c[1]), float(c[2]))

	var basis := Basis.IDENTITY
	var moments := Vector3.ONE
	var principal: Variant = sc.get("inertia_principal")
	if principal is Dictionary:
		var m: Array = principal.get("moments", [1.0, 1.0, 1.0])
		moments = Vector3(maxf(float(m[0]), 1e-12), maxf(float(m[1]), 1e-12), maxf(float(m[2]), 1e-12))
		var ax: Array = principal.get("axes", [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
		var col0 := Vector3(float(ax[0][0]), float(ax[1][0]), float(ax[2][0])).normalized()
		var col1 := Vector3(float(ax[0][1]), float(ax[1][1]), float(ax[2][1])).normalized()
		var col2 := Vector3(float(ax[0][2]), float(ax[1][2]), float(ax[2][2])).normalized()
		basis = Basis(col0, col1, col2)
	elif sc.has("inertia_com_kgm2"):
		var j: Array = sc["inertia_com_kgm2"]
		moments = Vector3(maxf(float(j[0][0]), 1e-12), maxf(float(j[1][1]), 1e-12), maxf(float(j[2][2]), 1e-12))

	var inv_sqrt := Vector3(1.0 / sqrt(moments.x), 1.0 / sqrt(moments.y), 1.0 / sqrt(moments.z))
	var max_inv := maxf(inv_sqrt.x, maxf(inv_sqrt.y, inv_sqrt.z))
	_semi = inv_sqrt / maxf(max_inv, 1e-12)

	_root = Node3D.new()
	_root.position = com
	_root.basis = basis
	add_child(_root)

	var ell_mat := unshaded(Color(0.35, 0.78, 1.0, 0.20), false, true)
	var sphere := MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = 1.0
	sm.height = 2.0
	sm.radial_segments = 32
	sm.rings = 16
	sphere.mesh = sm
	sphere.scale = _semi
	sphere.material_override = ell_mat
	sphere.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_root.add_child(sphere)

	# Three principal-plane wireframe rings for clear 3-D reading
	var ring_mat := unshaded(Color(0.55, 0.88, 1.0, 0.65), false, false)
	for plane in 3:
		var ring := MeshInstance3D.new()
		ring.mesh = _ellipse_ring(_semi, plane)
		ring.material_override = ring_mat
		ring.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		_root.add_child(ring)


static func _ellipse_ring(semi: Vector3, plane: int) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_LINE_STRIP)
	var n := 64
	for i in n + 1:
		var a := TAU * float(i) / float(n)
		var p := Vector3.ZERO
		if plane == 0:
			p = Vector3(semi.x * cos(a), semi.y * sin(a), 0.0)
		elif plane == 1:
			p = Vector3(semi.x * cos(a), 0.0, semi.z * sin(a))
		else:
			p = Vector3(0.0, semi.y * cos(a), semi.z * sin(a))
		st.add_vertex(p)
	return st.commit()


func update(ctx: Dictionary) -> void:
	var craft_r := 0.25
	var world: RefCounted = ctx.get("world")
	if world != null and world.craft != null:
		craft_r = maxf(float(world.craft.radius), 0.05)
	_root.scale = Vector3.ONE * (craft_r * 0.95)
