extends Node
## Generalized ADCS viewer.
##
##   <viewer> -- --connect HOST:PORT --token T [--assets DIR]     (from python -m GenADCS.backends.shared.viewer view)
##   <viewer> -- --log RUN.vizlog [--run ID] [--assets DIR]       (read a vizlog from disk)
##
## Options: --res WxH (fixed render size), --mode orbit|earth, --frame lvlh|inertial|body,
## --camera-dist M, --camera-yaw DEG, --camera-pitch DEG,
## --rate R, --max-face N (downscale textures), --check NAME --config FILE --out DIR,
## --render JOB.json --out DIR (offline video frames, see src/render.gd).

const D := preload("res://src/core/dmath.gd")
const Clock := preload("res://src/core/viz_clock.gd")
const StreamSource := preload("res://src/io/stream_source.gd")
const FileSource := preload("res://src/io/file_source.gd")
const Assets := preload("res://src/scene/assets.gd")
const World := preload("res://src/scene/world.gd")
const CameraRig := preload("res://src/camera/camera_rig.gd")
const Hud := preload("res://src/ui/hud.gd")
const Checks := preload("res://src/checks.gd")
const Renderer := preload("res://src/render.gd")

var opts: Dictionary = {}
var source: RefCounted  ## StreamSource or FileSource
var clock := Clock.new()
var assets := Assets.new()
var world: World
var rig := CameraRig.new()
var hud: Hud
var loaded_assets: Dictionary = {}
var last_frame: Dictionary = {}
var _fps_t := 0.0
var checks: RefCounted
var renderer: RefCounted
var focus_menu: PopupMenu
var pending_focus := ""
var pointer_down := Vector2.ZERO
var asset_prompt_file := ""
var asset_ready_file := ""
var asset_prompt_finished := false
var selected_model := "simulation"
var pending_model_request := ""

const NASA_MODELS := {
	"cloudsat": "CloudSat (C)", "cubesat_1ru": "CubeSat 1 RU", "cubesat_2ru": "CubeSat 2 RU",
	"icecube": "CubeSat - ICECube", "mirata": "CubeSat MiRaTa", "icesat2": "ICESat-2",
	"mms": "MMS (B)",
}


func _ready() -> void:
	opts = parse_args(OS.get_cmdline_user_args())
	var size := Vector2i.ZERO
	if opts.has("res"):
		var wh := String(opts["res"]).split("x")
		size = Vector2i(int(wh[0]), int(wh[1]))
	world = World.new(self, size)
	hud = Hud.new()
	add_child(hud)
	hud.setup_settings(world)
	asset_prompt_file = String(opts.get("asset-prompt-file", ""))
	asset_ready_file = String(opts.get("asset-ready-file", ""))
	if asset_prompt_file != "" and not FileAccess.file_exists(asset_prompt_file):
		hud.show_asset_notice(true)
	focus_menu = PopupMenu.new()
	focus_menu.add_item("Focus on Object", 0)
	focus_menu.id_pressed.connect(func(_id: int) -> void: _focus(pending_focus))
	add_child(focus_menu)
	get_viewport().size_changed.connect(func() -> void: world.resize_to(get_viewport().get_visible_rect().size))

	_log("opening data source")
	if not _open_source():
		var msg: String = source.error_message if source != null else "nothing to show"
		if opts.has("check"):
			Checks.finish(self, {"error": msg})
		elif opts.has("render"):
			Renderer.new(self)._finish(String(opts.get("out", OS.get_user_data_dir())), {"error": msg})
		else:
			hud.status.text = "Cannot open data: %s\n\nRun from Python: python -m GenADCS.backends.shared.viewer view run.vizlog" % msg
			set_process(false)
		_signal_asset_ready()
		return

	_log("data: %d rows, %d assets" % [source.store.n_rows, source.assets.size()])
	assets.max_face = int(opts.get("max-face", 0))
	if assets.open(String(opts.get("assets", ""))):
		loaded_assets = world.load_assets(assets)
	else:
		world.load_assets(assets)  # flat colours, procedural stars
	world.solar.load_textures(String(opts.get("assets", "")), world.earth_mat, world.moon_mat, world.sun.material_override)
	_log("textures loaded: %s" % [assets.load_ms])
	world.craft.build(source.scene, source.assets)
	selected_model = "simulation" if world.craft.source == "model" else "box"
	_log("spacecraft: %s, %d levels of detail, radius %.3f m" % [world.craft.source, world.craft.lods.size(), world.craft.radius])
	rig.fit_to_craft(world.craft.radius)
	rig.frame_kind = String(opts.get("frame", "lvlh"))
	if opts.has("camera-dist"):
		rig.dist = maxf(float(opts["camera-dist"]), rig.min_dist)
	if opts.has("camera-yaw"):
		rig.yaw = deg_to_rad(float(opts["camera-yaw"]))
	if opts.has("camera-pitch"):
		rig.pitch = deg_to_rad(clampf(float(opts["camera-pitch"]), -84.0, 84.0))
	if String(opts.get("mode", "orbit")) == "earth":
		rig.mode = CameraRig.Mode.EARTH
	world.set_exposure(String(opts.get("exposure", "artistic")), float(opts.get("ev", 0.0)))
	world.set_quality(String(opts.get("quality", "fast")))
	var scene: Dictionary = _scene_for_sat(String(source.run_id))
	var rids: Variant = source.get("run_ids")
	var sts: Variant = source.get("stores")
	var stores_dict: Dictionary = sts as Dictionary if sts is Dictionary else {}
	world.overlays.build(scene, source.manifest, source.store, world.craft, world.viewport, stores_dict, String(source.run_id))
	world.overlays.set_label_controller(Callable(world, "set_label_visibility"))
	world.craft.set_joint_store(source.store)
	if rids is PackedStringArray and sts is Dictionary and (rids as PackedStringArray).size() > 1:
		world.ensure_crafts(rids as PackedStringArray, String(source.run_id), source.scene, source.assets, sts as Dictionary, selected_model)
	elif world.crafts.has(world.active_sat_id):
		world.crafts[world.active_sat_id]["model"] = selected_model
	hud.layers.setup(world.overlays)
	hud.layers.setup_lighting_controller(world)
	_log("overlays: %d" % world.overlays.nodes.size())

	_update_range()
	clock.t = clock.t_min
	clock.rate = float(opts.get("rate", 1.0 if clock.t_max - clock.t_min < 3600.0 else 60.0))
	clock.follow_live = source.live
	hud.setup(clock, source)
	hud.setup_model_handler(_on_model_selected, selected_model, _on_model_spin)
	hud.timeline.reset_camera_requested.connect(reset_camera)

	_log("ready")
	_signal_asset_ready()
	if opts.has("render"):
		set_process(false)
		renderer = Renderer.new(self)  # keep a reference (see checks below)
		renderer.run(String(opts["render"]))
		return
	if opts.has("check"):
		set_process(false)
		# Keep a reference: a RefCounted freed mid-await silently drops its coroutine.
		checks = Checks.new(self)
		checks.run(String(opts["check"]))


func _signal_asset_ready() -> void:
	if asset_ready_file == "":
		return
	var file := FileAccess.open(asset_ready_file, FileAccess.WRITE)
	if file != null:
		file.close()


func _open_source() -> bool:
	if opts.has("connect"):
		var s := StreamSource.new()
		source = s
		var hp := String(opts["connect"]).rsplit(":", true, 1)
		if not s.open(hp[0], int(hp[1]), String(opts.get("token", "")), String(opts.get("run", ""))):
			return false
		if not s.live:
			return s.receive_all(120.0)
		var deadline := Time.get_ticks_msec() + 30000
		while s.store.n_rows < 2 and Time.get_ticks_msec() < deadline:
			s.poll()
			OS.delay_msec(5)
		if s.store.n_rows < 2:
			s.error_message = "timed out waiting for 2 rows from run '%s'" % s.run_id
			return false
		return true
	if opts.has("log"):
		var f := FileSource.new()
		source = f
		return f.open(String(opts["log"]), String(opts.get("run", "")))
	return false


func _update_range() -> void:
	clock.set_range(source.store.t_min(), source.store.t_max())


var _frame_count := 0


func _process(delta: float) -> void:
	if not asset_prompt_finished and asset_prompt_file != "" and FileAccess.file_exists(asset_prompt_file):
		asset_prompt_finished = true
		hud.show_asset_notice(false)
		world.solar.load_textures(String(opts.get("assets", "")), world.earth_mat, world.moon_mat, world.sun.material_override)
	_poll_model_request()
	_frame_count += 1
	if _frame_count == 1:
		_log("first frame")
	var new_rows: bool = source.poll()
	if source.live and new_rows:
		_update_range()
	clock.advance(delta)
	if source.has_method("request_ephemeris"):
		source.request_ephemeris(clock.t)
	render_at(clock.t)
	_fps_t += delta
	hud.set_runtime_notice(
		"LVLH unavailable (zero/collinear velocity); camera using inertial fallback"
		if rig.mode == CameraRig.Mode.ORBIT and rig.lvlh_fallback else ""
	)
	hud.refresh(clock, last_frame, _status_lines())


func _on_model_spin(axis: Vector3) -> void:
	world.craft.rotate_model_90(axis)


func _on_model_selected(name: String) -> void:
	pending_model_request = ""
	hud.show_asset_notice(false)
	if name == "box":
		world.craft.set_box(source.scene)
		world.craft.source = "Box"
		_fit_model_view()
		selected_model = name
		if world.crafts.has(world.active_sat_id):
			world.crafts[world.active_sat_id]["model"] = name
		hud._update_model_label(name)
		return
	if name == "simulation":
		world.craft.build(source.scene, source.assets)
		world.craft.source = "Simulation"
		_fit_model_view()
		selected_model = name
		if world.crafts.has(world.active_sat_id):
			world.crafts[world.active_sat_id]["model"] = name
		hud._update_model_label(name)
		return
	if not NASA_MODELS.has(name):
		return
	var model_path := String(opts.get("assets", "")).path_join("spacecraft_models").path_join(name + ".godot.glb")
	if FileAccess.file_exists(model_path) and world.craft.set_catalog_model(model_path, NASA_MODELS[name]):
		_fit_model_view()
		selected_model = name
		if world.crafts.has(world.active_sat_id):
			world.crafts[world.active_sat_id]["model"] = name
		hud._update_model_label(name)
		return
	var request_path := String(opts.get("model-request-file", ""))
	if request_path == "" or String(opts.get("model-response-file", "")) == "":
		push_warning("NASA spacecraft models require launching through the Python viewer so AssetManager can request downloads.")
		return
	pending_model_request = "%s-%d" % [name, Time.get_ticks_usec()]
	hud.show_asset_notice(true)
	var file := FileAccess.open(request_path, FileAccess.WRITE)
	if file != null:
		file.store_string(JSON.stringify({"id": pending_model_request, "model": name}))
		file.close()
	else:
		pending_model_request = ""
		hud.show_asset_notice(false)
		push_warning("Could not request the selected NASA spacecraft model.")


func _poll_model_request() -> void:
	if pending_model_request == "":
		return
	var response_path := String(opts.get("model-response-file", ""))
	if not FileAccess.file_exists(response_path):
		return
	var response: Variant = JSON.parse_string(FileAccess.get_file_as_string(response_path))
	if not response is Dictionary or String(response.get("id", "")) != pending_model_request:
		return
	var requested_name := ""
	for key: String in NASA_MODELS:
		if pending_model_request.begins_with(key + "-"):
			requested_name = key
			break
	var succeeded := bool(response.get("ok", false)) and requested_name != ""
	if succeeded:
		var path := String(opts.get("assets", "")).path_join("spacecraft_models").path_join(requested_name + ".godot.glb")
		succeeded = world.craft.set_catalog_model(path, NASA_MODELS[requested_name])
	if succeeded:
		_fit_model_view()
		selected_model = requested_name
		if world.crafts.has(world.active_sat_id):
			world.crafts[world.active_sat_id]["model"] = requested_name
		hud._update_model_label(requested_name)
	else:
		hud._update_model_label(selected_model)
	pending_model_request = ""
	hud.show_asset_notice(false)


func _fit_model_view() -> void:
	rig.fit_to_craft(world.craft.radius)


## Pose the world for time t with the current camera. Returns the frame sample.
func render_at(t: float) -> Dictionary:
	last_frame = source.store.sample_extended(t)
	if source.has_method("apply_ephemeris"):
		source.apply_ephemeris(last_frame, t)
	var extra_frames := {}
	var sts: Variant = source.get("stores")
	if sts is Dictionary:
		var stores_d := sts as Dictionary
		for id: String in world.crafts:
			if id != world.active_sat_id and stores_d.has(id):
				var st: RefCounted = stores_d[id]
				extra_frames[id] = st.sample_extended(t)
	var cam: Array = rig.compute(last_frame)
	world.update(last_frame, cam[0], cam[1], extra_frames)
	return last_frame


func _status_lines() -> PackedStringArray:
	var f := last_frame
	var lines := PackedStringArray()  # the time itself is on the timeline
	var rids: Variant = source.get("run_ids")
	if rids is PackedStringArray and (rids as PackedStringArray).size() > 1:
		var ids := rids as PackedStringArray
		var idx: int = ids.find(String(source.run_id)) + 1
		lines.append("Satellite %s (%d/%d)   [Tab: switch]" % [source.run_id, idx, ids.size()])
	var synth: Variant = source.manifest.get("synthesized_channels", [])
	var r_omitted: bool = synth is Array and (synth as Array).has("r_sc")
	var v_omitted: bool = synth is Array and (synth as Array).has("v_sc")
	var alt_str := "Altitude — (omitted)" if (r_omitted or not D.is_finite_vec(f["r_sc"])) else \
		"Altitude %.1f km" % ((D.norm(f["r_sc"]) - World.R_EARTH) / 1000.0)
	var speed_str := "speed — (omitted)" if (v_omitted or not D.is_finite_vec(f["v_sc"])) else \
		"speed %.3f km/s" % (D.norm(f["v_sc"]) / 1000.0)
	lines.append("%s   %s" % [alt_str, speed_str])
	var sf: float = f["shadow_factor"]
	lines.append("Sunlit" if sf >= 1.0 else ("Eclipse" if sf <= 0.0 else "Penumbra %.0f%%" % (100.0 * sf)))
	if f.has("pointing_err"):
		var pe: float = (f["pointing_err"] as PackedFloat64Array)[0]
		if not is_nan(pe) and not is_inf(pe):
			lines.append("Pointing error %.3f deg" % rad_to_deg(pe))
	lines.append(rig.describe())
	var live := "   LIVE" if source.live and clock.follow_live else ""
	lines.append("%d fps%s" % [Engine.get_frames_per_second(), live])
	return lines


## UTC for t seconds after the epoch (ignores a leap second inside the run).
func utc_string(t: float) -> String:
	var iso: Variant = source.manifest.get("epoch", {}).get("iso_utc")
	if not iso is String:
		return "t = %.1f s" % t
	var base := Time.get_unix_time_from_datetime_string(String(iso).trim_suffix("Z"))
	var frac := float(String(iso).get_slice(".", 1).trim_suffix("Z")) / 1000.0 if "." in String(iso) else 0.0
	var u := base + frac + t
	return "%s UTC   (t = %.1f s)" % [Time.get_datetime_string_from_unix_time(int(floor(u)), true), t]


func _unhandled_input(event: InputEvent) -> void:
	var mouse := event as InputEventMouseButton
	if mouse != null and mouse.button_index in [MOUSE_BUTTON_LEFT, MOUSE_BUTTON_RIGHT]:
		if mouse.pressed:
			pointer_down = mouse.position
		elif mouse.position.distance_to(pointer_down) < 5.0 and not last_frame.is_empty():
			pending_focus = world.pick_body(mouse.position, last_frame)
			if pending_focus != "":
				focus_menu.set_item_text(0, "Focus on " + pending_focus.to_upper())
				focus_menu.position = Vector2i(mouse.position)
				focus_menu.popup()
	if rig.handle_input(event):
		return
	var key := event as InputEventKey
	if key != null and key.pressed and key.keycode in [KEY_LEFT, KEY_RIGHT]:  # repeats while held
		var d := -1 if key.keycode == KEY_LEFT else 1
		if key.shift_pressed:
			hud.timeline.jump_event(d)
		else:
			hud.timeline.step_row(d)
		return
	if key != null and key.pressed and not key.echo:
		match key.keycode:
			KEY_B: hud.timeline.add_bookmark()
			KEY_T: hud.timeline.open_time_entry()
			KEY_F: hud.timeline.fit_view()
			KEY_I: hud.card.enabled = not hud.card.enabled
			KEY_SPACE: clock.toggle_pause()
			KEY_R:
				clock.seek(clock.t_min)
				clock.paused = true
			KEY_PERIOD: clock.faster()
			KEY_COMMA: clock.slower()
			KEY_1: _orbit("lvlh")
			KEY_2: _orbit("inertial")
			KEY_3: _orbit("body")
			KEY_4: rig.mode = CameraRig.Mode.EARTH
			KEY_L: clock.follow_live = source.live
			KEY_V: world.overlays.toggle_group("vectors")
			KEY_A: world.overlays.toggle_group("axes")
			KEY_G: world.overlays.toggle_group("tracks")
			KEY_O: world.overlays.toggle_all()
			KEY_H: hud.help.visible = not hud.help.visible
			KEY_E: world.set_exposure("physical" if world.exposure_mode == "artistic" else "artistic", world.exposure_ev)
			KEY_Q:
				var names := World.QUALITY.keys()
				world.set_quality(names[(names.find(world.quality) + 1) % names.size()])
			KEY_BRACKETLEFT: world.set_exposure(world.exposure_mode, world.exposure_ev - 1.0)
			KEY_BRACKETRIGHT: world.set_exposure(world.exposure_mode, world.exposure_ev + 1.0)
			KEY_TAB: _switch_satellite(-1 if key.shift_pressed else 1)
			KEY_HOME:
				reset_camera()


func _switch_satellite(delta: int) -> void:
	var rids: Variant = source.get("run_ids")
	if not (rids is PackedStringArray) or (rids as PackedStringArray).size() <= 1:
		return
	var ids := rids as PackedStringArray
	var cur: int = ids.find(String(source.run_id))
	var nxt: int = posmod(cur + delta, ids.size())
	_select_satellite(ids[nxt])


func _scene_for_sat(sat_id: String) -> Dictionary:
	var scene: Dictionary = source.scene.duplicate()
	var sats_v: Variant = source.scene.get("satellites", {})
	if sats_v is Dictionary and (sats_v as Dictionary).has(sat_id):
		var s_scene: Dictionary = (sats_v as Dictionary)[sat_id]
		for k: String in ["spacecraft", "sensors", "actuators", "overlays"]:
			if s_scene.has(k):
				scene[k] = s_scene[k]
	if not scene.has("overlays"):
		scene["overlays"] = [{"id": "body_axes", "type": "triad", "frame": "body", "visible": false}]
	return scene


func _select_satellite(next_id: String) -> void:
	if not source.has_method("select_run") or not source.select_run(next_id):
		return
	world.set_active_craft(next_id)
	if world.crafts.has(next_id):
		selected_model = String(world.crafts[next_id].get("model", selected_model))
		hud._update_model_label(selected_model)
	var scene: Dictionary = _scene_for_sat(next_id)
	var sts: Variant = source.get("stores")
	var stores_dict: Dictionary = sts as Dictionary if sts is Dictionary else {}
	world.overlays.build(scene, source.manifest, source.store, world.craft, world.viewport, stores_dict, String(source.run_id))
	hud.layers.setup(world.overlays)
	_update_range()
	hud.timeline.switch_source(source)
	_log("switched focus to %s" % next_id)


func reset_camera() -> void:
	_orbit("lvlh")
	rig.fit_to_craft(world.craft.radius)
	rig.yaw = deg_to_rad(-140.0)
	rig.pitch = deg_to_rad(18.0)


func _orbit(kind: String) -> void:
	rig.mode = CameraRig.Mode.ORBIT
	rig.focus_name = "spacecraft"
	hud.focus.text = "FOCUS: SPACECRAFT"
	rig.frame_kind = kind


func _focus(name: String) -> void:
	var sts: Variant = source.get("stores")
	if sts is Dictionary and (sts as Dictionary).has(name):
		_select_satellite(name)
		_orbit("lvlh")
		hud.focus.text = "FOCUS: " + name.to_upper()
		return
	if name == "spacecraft":
		_orbit("lvlh")
		return
	rig.focus_name = name
	rig.mode = CameraRig.Mode.EARTH if name == "earth" else CameraRig.Mode.BODY
	var radii := {"sun": 695700000.0, "earth": World.R_EARTH, "moon": World.R_MOON,
		"mercury": 2439500.0, "venus": 6052000.0, "mars": 3396000.0,
		"jupiter": 71492000.0, "saturn": 60268000.0,
		"uranus": 25559000.0, "neptune": 24764000.0}
	rig.earth_dist = 4.0 * radii.get(name, World.R_EARTH)
	rig.focus_radius = radii.get(name, World.R_EARTH)
	hud.focus.text = "FOCUS: " + name.to_upper()


func _notification(what: int) -> void:
	if what == NOTIFICATION_WM_CLOSE_REQUEST:
		if source != null:
			var c: Variant = source.get("client")
			if c is RefCounted:
				var tcp: Variant = (c as RefCounted).get("tcp")
				if tcp is StreamPeerTCP:
					(tcp as StreamPeerTCP).disconnect_from_host()
		get_tree().quit(0)


func _log(msg: String) -> void:
	print("[viewer %.1fs] %s" % [Time.get_ticks_msec() / 1000.0, msg])


static func parse_args(argv: PackedStringArray) -> Dictionary:
	var out := {}
	var i := 0
	while i < argv.size():
		var a := argv[i]
		if a.begins_with("--"):
			var key := a.substr(2)
			if i + 1 < argv.size() and not argv[i + 1].begins_with("--"):
				out[key] = argv[i + 1]
				i += 1
			else:
				out[key] = true
		i += 1
	return out
