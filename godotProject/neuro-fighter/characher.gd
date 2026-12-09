class_name Character
extends Node2D

@export var anim_player: AnimationPlayer

var receiving_input: bool = true
var blocking: bool = false
var attack_type: String = ""

var HP: int = 200:
	set(n):
		HP = n
		SignalBus.player_hp_changed.emit(HP)

func _ready() -> void:
	SignalBus.enemy_attacks.connect(handle_enemy_attack)
	ServerPoll.neuro_action.connect(perform_action)

func _input(event: InputEvent) -> void:
	if event.is_action_pressed("right_punch"):
		perform_action("right_punch")
	elif event.is_action_pressed("left_punch"):
		perform_action("left_punch")
	elif event.is_action_pressed("block"):
		perform_action("block")

func perform_action(action: String) -> void:
	if get_tree().paused or not receiving_input or HP <= 0:
		return

	match action:
		"right_punch":
			attack_type = "right"
			anim_player.play("punch_right")
		"left_punch":
			attack_type = "left"
			anim_player.play("punch_left")
		"block":
			blocking = true
			anim_player.play("block")
		_:
			return

	print("Character action: ", action)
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
