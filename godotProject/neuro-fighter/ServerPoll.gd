extends Node

signal neuro_action(action: String)

@export var api_url: String = "http://127.0.0.1:8000/prediction"
@export var request_interval: float = 0.5

var http: HTTPRequest
var timer: Timer
var request_pending: bool = false

var bindings: Dictionary = {
	"LEFT_HAND": "left_punch",
	"RIGHT_HAND": "right_punch",
	"BOTH_HANDS": "block",
	"BOTH_FEET": "pause",
	"REST": ""
}

func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS

	timer = Timer.new()
	add_child(timer)
	timer.wait_time = request_interval

	http = HTTPRequest.new()
	add_child(http)
	http.timeout = 1.5

	http.request_completed.connect(_on_response)
	timer.timeout.connect(request_prediction)
	timer.start()

func request_prediction() -> void:
	if request_pending:
		return

	var error = http.request(api_url)

	if error == OK:
		request_pending = true
	else:
		print("HTTP request error: ", error)

func _on_response(
	result: int,
	response_code: int,
	_headers: PackedStringArray,
	body: PackedByteArray
) -> void:
	request_pending = false

	if result != HTTPRequest.RESULT_SUCCESS or response_code != 200:
		print("HTTP response error: ", response_code)
		return

	var data = JSON.parse_string(body.get_string_from_utf8())

	if not data is Dictionary:
		return

	if not data.get("available", false):
		return

	var predicted_class = str(data.get("class", "REST"))
	var action = str(bindings.get(predicted_class, ""))

	if action == "":
		return

	if action == "pause" and not data.get("feet_trigger", false):
		return

	print("BCI command: ", action)
	neuro_action.emit(action)
