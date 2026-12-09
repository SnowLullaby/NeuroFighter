extends Node

signal player_attacks(attack_type: String)
signal enemy_attacks(attack_type: String)

signal enemy_hp_changed(hp: int)
signal player_hp_changed(hp: int)

signal enemy_defeated()
signal player_defeated()
