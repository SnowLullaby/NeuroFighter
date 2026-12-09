class_name Enemy extends Node2D

var jitter_tween: Tween
@export var head: Sprite2D
@export var aciton_timer: Timer
@export var anim_player: AnimationPlayer

var active: bool = true

var attack_type: String = ""
var HP: int = 100 : 
	set(n): 
		HP = n
		SignalBus.enemy_hp_changed.emit(HP)

# Called when the node enters the scene tree for the first time.
func _ready() -> void:
	aciton_timer.timeout.connect(choose_action)
	SignalBus.player_attacks.connect(handle_player_attack)
	jitter_head()

func choose_action() -> void: 
	if !active: 
		return
	
	var factor: int = randi_range(0, 1)
	match(factor): 
		0: 
			attack_left()
		1: 
			attack_right()

func attack_right() -> void: 
	attack_type = "right"
	anim_player.play("punch_right")

func attack_left() -> void: 
	attack_type = "left"
	anim_player.play("punch_left")

func attack_player() -> void:
	SignalBus.enemy_attacks.emit(attack_type)

func handle_player_attack(type: String) -> void: 
	if !active: 
		return
	
	self.HP -= 10
	if HP <= 0: 
		active = false
		anim_player.play("defeat")
		await anim_player.animation_finished
		SignalBus.enemy_defeated.emit()

func jitter_head() -> void: 
	if !active: 
		pass
	var offset: Vector2 = Vector2(randi_range(5, 12), randi_range(5, 12))
	if jitter_tween: 
		jitter_tween.kill()
	jitter_tween = create_tween()
	jitter_tween.finished.connect(jitter_head)
	jitter_tween.tween_property(head, "position", offset, 0.2)

# Called every frame. 'delta' is the elapsed time since the previous frame.
func _process(delta: float) -> void:
	pass
