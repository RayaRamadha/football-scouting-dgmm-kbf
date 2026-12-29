"""Daftar atribut teknis dan pemetaan kategori resmi EA.

Dataset memiliki 36 kolom berprefiks kategori, tetapi `skill_moves` adalah
bintang 1-5 (bukan atribut 0-99), sehingga dikeluarkan. Sisanya 35 atribut
teknis: 29 atribut pemain lapangan + 6 atribut GK.
"""

# Kategori mengikuti prefiks kolom bawaan EA/SoFIFA.
EA_CATEGORIES = {
    "attacking": [
        "attacking_crossing", "attacking_finishing", "attacking_heading_accuracy",
        "attacking_short_passing", "attacking_volleys",
    ],
    "skill": [
        "skill_dribbling", "skill_curve", "skill_fk_accuracy",
        "skill_long_passing", "skill_ball_control",
    ],
    "movement": [
        "movement_acceleration", "movement_sprint_speed", "movement_agility",
        "movement_reactions", "movement_balance",
    ],
    "power": [
        "power_shot_power", "power_jumping", "power_stamina",
        "power_strength", "power_long_shots",
    ],
    "mentality": [
        "mentality_aggression", "mentality_interceptions", "mentality_positioning",
        "mentality_vision", "mentality_penalties", "mentality_composure",
    ],
    "defending": [
        "defending_marking_awareness", "defending_standing_tackle",
        "defending_sliding_tackle",
    ],
    "goalkeeping": [
        "goalkeeping_diving", "goalkeeping_handling", "goalkeeping_kicking",
        "goalkeeping_positioning", "goalkeeping_reflexes", "goalkeeping_speed",
    ],
}

TECH_ATTRS = [a for cols in EA_CATEGORIES.values() for a in cols]          # 35
GK_ATTRS = EA_CATEGORIES["goalkeeping"]                                    # 6
NON_GK_ATTRS = [a for a in TECH_ATTRS if a not in GK_ATTRS]                # 29

# Kolom identitas/manajerial yang dipertahankan untuk KBF dan antarmuka web.
ID_COLS = [
    "player_id", "short_name", "long_name", "player_positions",
    "overall", "potential", "value_eur", "wage_eur", "age",
    "height_cm", "weight_kg", "club_team_id", "club_name",
    "league_name", "league_level", "nationality_name", "preferred_foot", "player_face_url",
]

Z_PREFIX = "z_"


def z_cols(attrs=None):
    """Nama kolom Z-score untuk daftar atribut."""
    return [Z_PREFIX + a for a in (attrs if attrs is not None else TECH_ATTRS)]
