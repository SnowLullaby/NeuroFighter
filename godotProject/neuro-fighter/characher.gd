class_name Character
extends Node2D

@export var anim_player: AnimationPlayer

var receiving_input: bool = true
var blocking: bool = false
var attack_type: String = ""

var HP: int = 200 : 
	set(n): 
		HP = n
		SignalBus.player_hp_changed.emit(HP)

# Called when the node enters the scene tree for the first time.
func _ready() -> void:
	SignalBus.enemy_attacks.connect(handle_enemy_attack)

func _input(event: InputEvent) -> void:
	if !receiving_input: 
		return
	if !(event is InputEventMouseButton): 
		return
	if (event as InputEventMouseButton).button_index == MOUSE_BUTTON_LEFT: 
		attack_type = "left"
		anim_player.play("punch_left")
	if (event as InputEventMouseButton).button_index == MOUSE_BUTTON_RIGHT: 
		attack_type = "right"
		anim_player.play("punch_right")
	if (event as InputEventMouseButton).button_index == MOUSE_BUTTON_MIDDLE: 
		blocking = true
		anim_player.play("block")
	handle_input_block()

func handle_input_block() -> void: 
	receiving_input = false
	await anim_player.animation_finished
	blocking = false
	receiving_input = true

func attack_enemy() -> void: 
	SignalBus.player_attacks.emit(attack_type)

func handle_enemy_attack(type: String) -> void: 
	if blocking: 
		return
	self.HP -= 10
	if HP <= 0: 
		SignalBus.player_defeated.emit()

# Called every frame. 'delta' is the elapsed time since the previous frame.
func _process(delta: float) -> void:
	if !receiving_input: 
		return
	if Input.is_action_just_pressed("right_punch"):
		attack_type = "right"
		anim_player.play("punch_right")
		handle_input_block()
	if Input.is_action_just_pressed("left_punch"):
		attack_type = "left"
		anim_player.play("punch_left")
		handle_input_block()
	if Input.is_action_just_pressed("block"):
		blocking = true
		anim_player.play("block")
		handle_input_block()
