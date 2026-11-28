extends Control
## Overlay menus (top right). Keys V, A, G toggle a whole group; each menu
## controls its individual overlays.

const Th := preload("res://src/ui/timeline/theme.gd")
const KEYS := {"vectors": "V", "labels": "", "axes": "A", "tracks": "G", "hardware": ""}
const NAMES := {"vectors": "Vectors", "labels": "Labels", "axes": "Axes", "tracks": "Tracks", "hardware": "Hardware"}

var overlays: RefCounted  ## OverlayManager
var world: RefCounted
var ui := 1.0
var font: Font
var _chips: Array = []  ## [{group, rect}]
var _hover := ""
var _key := []  ## what was drawn, to redraw only on change
var _menus: Dictionary = {}
var _night_vision_rect := Rect2()


func _ready() -> void:
	font = Th.font()
	mouse_filter = Control.MOUSE_FILTER_STOP
	for g: String in ["vectors", "labels", "axes", "tracks", "hardware"]:
		var menu := PopupMenu.new()
		menu.hide_on_checkable_item_selection = false
		add_child(menu)
		_menus[g] = menu
		menu.id_pressed.connect(func(id: int) -> void:
			var keys: Array = menu.get_meta("keys", [])
			if id >= 0 and id < keys.size():
				overlays.toggle_item(g, String(keys[id]))
				menu.set_item_checked(id, not menu.is_item_checked(id))
				queue_redraw())
	get_viewport().size_changed.connect(_relayout)


func setup(manager: RefCounted) -> void:
	overlays = manager
	_relayout()


func setup_lighting_controller(scene_world: RefCounted) -> void:
	world = scene_world
	queue_redraw()


func _relayout() -> void:
	if overlays == null or not is_inside_tree():
		return
	ui = clampf(get_viewport_rect().size.y / 1080.0, 1.0, 2.0)
	var fs := int(round(Th.FONT_SIZE * ui))
	var pad := 6.0 * ui
	var h := 30.0 * ui
	var x := pad
	_chips.clear()
	for g: String in overlays.groups():
		var w := 46.0 * ui + font.get_string_size(NAMES[g], HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x + 12.0 * ui
		_chips.append({"group": g, "rect": Rect2(x, pad, w, h)})
		x += w + 4.0 * ui
	visible = not _chips.is_empty()
	size = Vector2(x - 4.0 * ui + pad, h * 2.0 + 3.0 * pad)
	position = Vector2(get_viewport_rect().size.x - size.x - 16.0 * ui, 12.0 * ui)
	_night_vision_rect = Rect2(Vector2(size.x - 38.0 * ui, h + 2.0 * pad), Vector2(32.0 * ui, 28.0 * ui))
	queue_redraw()


## Redraw only when a group's state or the hover changes (called every frame by the HUD).
func refresh() -> void:
	if overlays == null:
		return
	var states := []
	for g: String in overlays.groups():
		for item: Dictionary in overlays.menu_items(g):
			states.append([item["key"], item["checked"]])
	var key := [overlays.shown.duplicate(), states, _hover, ui, bool(world != null and world.always_day)]
	if key != _key:
		_key = key
		queue_redraw()


func _gui_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion:
		var h := _chip_at((event as InputEventMouseMotion).position)
		if h != _hover:
			_hover = h
			tooltip_text = ("%s options%s" % [NAMES[h], " (%s toggles all)" % KEYS[h] if KEYS[h] != "" else ""]) if h != "" else ""
			queue_redraw()
	elif event is InputEventMouseButton:
		var e := event as InputEventMouseButton
		if e.pressed and e.button_index == MOUSE_BUTTON_LEFT:
			var g := _chip_at(e.position)
			if g != "":
				if _arrow_at(g, e.position):
					_open_menu(g)
				else:
					overlays.toggle_group(g)
					queue_redraw()
			elif world != null and _night_vision_rect.has_point(e.position):
				world.set_always_day(not world.always_day)
				queue_redraw()
		accept_event()


func _open_menu(group: String) -> void:
	var menu: PopupMenu = _menus[group]
	if menu.visible:
		menu.hide()
		return
	for other: PopupMenu in _menus.values():
		if other.visible:
			other.hide()
	menu.clear()
	var keys := []
	for item: Dictionary in overlays.menu_items(group):
		var id := keys.size()
		keys.append(item["key"])
		var label := String(item["label"])
		if not label.is_empty():
			label = label.left(1).to_upper() + label.substr(1)
		menu.add_check_item(label, id)
		menu.set_item_checked(id, bool(item["checked"]))
	menu.set_meta("keys", keys)
	var r := Rect2()
	for chip: Dictionary in _chips:
		if chip["group"] == group:
			r = chip["rect"]
			break
	menu.position = Vector2i(global_position + Vector2(r.position.x, r.end.y + 4.0 * ui))
	menu.popup()


func _notification(what: int) -> void:
	if what == NOTIFICATION_MOUSE_EXIT and _hover != "":
		_hover = ""
		queue_redraw()


func _chip_at(p: Vector2) -> String:
	for c: Dictionary in _chips:
		if (c["rect"] as Rect2).has_point(p):
			return c["group"]
	return ""


func _arrow_at(group: String, p: Vector2) -> bool:
	for chip: Dictionary in _chips:
		if chip["group"] == group:
			var r: Rect2 = chip["rect"]
			return p.x >= r.end.x - 24.0 * ui
	return false


func _draw() -> void:
	if overlays == null or _chips.is_empty():
		return
	draw_style_box(Th.panel_box(ui), Rect2(Vector2.ZERO, size))
	var fs := int(round(Th.FONT_SIZE * ui))
	for c: Dictionary in _chips:
		var r: Rect2 = c["rect"]
		var g: String = c["group"]
		var on := bool(overlays.shown.get(g, false))
		var hot := g == _hover
		var box := StyleBoxFlat.new()
		box.set_corner_radius_all(int(r.size.y / 2))
		box.bg_color = Th.ACCENT_SOFT if on else (Th.BUTTON_HOVER if hot else Color(0, 0, 0, 0))
		box.border_color = Color(Th.ACCENT, 0.55) if on else Color(1, 1, 1, 0.10)
		box.set_border_width_all(1)
		draw_style_box(box, r)
		var col := Th.TEXT if on else (Th.TEXT_DIM if hot else Th.TEXT_FAINT)
		_icon(g, Vector2(r.position.x + 17.0 * ui, r.get_center().y), col if not on else Th.ACCENT)
		draw_string(font, Vector2(r.position.x + 30.0 * ui, r.get_center().y + fs * 0.36), NAMES[g],
			HORIZONTAL_ALIGNMENT_LEFT, -1, fs, col)
		var cx := r.end.x - 13.0 * ui
		var cy := r.get_center().y
		draw_colored_polygon(PackedVector2Array([Vector2(cx - 4.0 * ui, cy - 2.0 * ui),
			Vector2(cx + 4.0 * ui, cy - 2.0 * ui), Vector2(cx, cy + 3.0 * ui)]), col)
	if world != null:
		var on: bool = bool(world.always_day)
		var rect := _night_vision_rect
		var box := StyleBoxFlat.new()
		box.set_corner_radius_all(int(7.0 * ui))
		box.bg_color = Th.ACCENT_SOFT if on else (Th.BUTTON_HOVER if _night_vision_rect.has_point(get_local_mouse_position()) else Color(0, 0, 0, 0))
		box.border_color = Color(Th.ACCENT, 0.55) if on else Color(1, 1, 1, 0.10)
		box.set_border_width_all(1)
		draw_style_box(box, rect)
		_draw_night_vision(rect.get_center(), Th.ACCENT if on else Th.TEXT_DIM)


func _icon(group: String, c: Vector2, col: Color) -> void:
	var s := 6.0 * ui
	var w := 1.6 * ui
	match group:
		"vectors":  # an arrow
			var a := c + Vector2(-s, s * 0.7)
			var b := c + Vector2(s, -s * 0.7)
			draw_line(a, b, col, w)
			var d := (b - a).normalized()
			var n := Vector2(-d.y, d.x)
			draw_colored_polygon(PackedVector2Array([b + d * 1.5 * ui, b - d * 4.5 * ui + n * 3.0 * ui, b - d * 4.5 * ui - n * 3.0 * ui]), col)
		"axes":  # three axes from a corner
			var o := c + Vector2(-s * 0.6, s * 0.6)
			draw_line(o, o + Vector2(s * 1.6, 0), col, w)
			draw_line(o, o + Vector2(0, -s * 1.6), col, w)
			draw_line(o, o + Vector2(s * 1.0, -s * 1.0), col, w)
		"tracks":  # an orbit arc
			draw_arc(c + Vector2(0, s * 0.9), s * 1.2, PI * 1.05, PI * 1.95, 12, col, w)
			draw_circle(c + Vector2(s * 0.85, s * 0.05), 1.8 * ui, col)
		"labels":  # text glyph
			draw_string(font, c + Vector2(-s * 0.75, s * 0.7), "T", HORIZONTAL_ALIGNMENT_LEFT, -1,
				int(round(12.0 * ui)), col)
		"hardware":  # small sensor/actuator box
			draw_rect(Rect2(c - Vector2(s * 0.65, s * 0.65), Vector2(s * 1.3, s * 1.3)), col, false, w)
			draw_circle(c, 1.8 * ui, col)


func _draw_night_vision(c: Vector2, col: Color) -> void:
	var w := 1.8 * ui
	var s := ui
	# Two ocular cups with a bridge and short mounting strap.
	draw_arc(c + Vector2(-6.0 * s, 0), 5.0 * s, 0.0, TAU, 16, col, w)
	draw_arc(c + Vector2(6.0 * s, 0), 5.0 * s, 0.0, TAU, 16, col, w)
	draw_line(c + Vector2(-1.0 * s, -2.0 * s), c + Vector2(1.0 * s, -2.0 * s), col, w)
	draw_line(c + Vector2(-10.0 * s, -1.0 * s), c + Vector2(-13.0 * s, -4.0 * s), col, w)
	draw_line(c + Vector2(10.0 * s, -1.0 * s), c + Vector2(13.0 * s, -4.0 * s), col, w)
