extends Node

@export var api_url: String = "http://127.0.0.1:8000/prediction"
@export var request_interval: float = 0.5

@onready var http: HTTPRequest
@onready var timer: Timer

var request_pending: bool = false


@export var confidence_threshold: float = 0.7

@export var bindings: Dictionary = {
	"LEFT_HAND": "left_punch",
	"RIGHT_HAND": "right_punch",
	"BOTH_HANDS": "block",
	"BOTH_FEET": "pause",
	"REST": ""
}

var active_action: String = ""

func _ready() -> void:
	timer = Timer.new()
	add_child(timer)
	timer.wait_time = 0.5
	
	http = HTTPRequest.new()
	add_child(http)
	
	http.timeout = 1.5
	http.request_completed.connect(_on_response)
	timer.timeout.connect(request_prediction)
	timer.start()

# Отправляем GET-запрос к Python
func request_prediction() -> void:
	if request_pending:
		return
	var error = http.request(api_url)

	if error == OK:
		request_pending = true
	else:
		apply_prediction("REST", 0.0)


# Получаем ответ от Python
func _on_response(
	result: int,
	response_code: int,
	headers: PackedStringArray,
	body: PackedByteArray
) -> void:
	request_pending = false

	if result != HTTPRequest.RESULT_SUCCESS or response_code != 200:
		apply_prediction("REST", 0.0)
		return
	var data = JSON.parse_string(body.get_string_from_utf8())

	if not data is Dictionary:
		apply_prediction("REST", 0.0)
		return

	var predicted_class = str(data.get("class", "REST"))
	var confidence = float(data.get("confidence", 0.0))
	# Вызываем ранее написанный маппинг
	apply_prediction(predicted_class, confidence)

func apply_prediction(predicted_class: String,
					  confidence: float) -> void:

	var action: String = ""

	if confidence >= confidence_threshold:
		action = bindings.get(predicted_class, "")

	if action == active_action:
		return

	# Отпускаем предыдущее действие
	if active_action != "":
		Input.action_release(active_action)

	active_action = ""

	# Активируем новое действие
	if action != "" and InputMap.has_action(action):
		Input.action_press(action)
		active_action = action
