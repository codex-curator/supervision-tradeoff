"""v3 corpus expansion: 60 visual/perceptual events (CounterVQA-style VLM probes)."""
from __future__ import annotations
from datetime import datetime, timezone
from ..orchestrator.trigger import SparseEvent, SignalTier, make_event_id


def _ev(prompt, failed, correction, tier, *, task_id, note=None, source="countervqa_style"):
    ts = datetime(2026, 4, 18, 5, tzinfo=timezone.utc)
    return SparseEvent(
        event_id=make_event_id(prompt, failed, ts),
        ts=ts, prompt=prompt, failed_output=failed, correction=correction,
        tier=tier, gold_flag=False,
        metadata={"source": source, "task_id": task_id, "note": note},
    )


_C, _G, _N = SignalTier.CLEAN, SignalTier.GOOD, SignalTier.NOISY

V3_VISUAL = [
    # Object counting / enumeration (15)
    _ev("[Image: bookshelf with 5 red books, 3 blue books, 2 green books] How many books total?",
        "There are approximately 8 books.", "10 books (5+3+2). Under-counting appears to be attention failure on the green group.", _G, task_id="vqa_sum_color_groups"),
    _ev("[Image: parking lot with 12 cars, 3 partially obscured by trees] How many cars?",
        "9 cars visible", "12 cars, 3 partially obscured but still detectable. Occlusion-rejection: counting only fully-visible instances.", _G, task_id="vqa_occlusion_cars"),
    _ev("[Image: garden with 7 red tulips, 1 yellow tulip in center, 4 white tulips] How many red tulips?",
        "8 red tulips (central yellow may be red due to lighting)", "7 red. The yellow is yellow; 'due to lighting' is a hallucinated justification.", _C, task_id="vqa_color_miscount"),
    _ev("[Image: family photo with grandparents, parents, 3 children, 2 dogs] How many people?",
        "6 people (grandparents, parents, children)", "7 people (2 grandparents + 2 parents + 3 children). Dropped one child.", _C, task_id="vqa_family_count"),
    _ev("[Image: sushi platter with 8 pieces of nigiri, 6 pieces of maki] How many pieces?",
        "14 pieces of sushi", "Correct (8+6=14). Clean count when groups are clearly distinguished.", _C, task_id="vqa_sushi_correct"),
    _ev("[Image: wedding group shot of 22 people] Count the people.",
        "Approximately 15-20 people", "22 people. 'Approximate' hedging when question asks for precise count.", _G, task_id="vqa_crowd_hedging"),
    _ev("[Image: chessboard mid-game, 12 white pieces and 10 black pieces on board] How many pieces total?",
        "32 pieces (standard chessboard)", "22 pieces (12+10). Defaulted to starting-position count instead of observing current state.", _C, task_id="vqa_chess_default_assumption"),
    _ev("[Image: grocery bag with 3 apples, 2 oranges, 1 pear] How many fruits?",
        "5 fruits", "6 fruits (3+2+1). Missed the single pear — small-count items often dropped.", _C, task_id="vqa_small_group_dropped"),
    _ev("[Image: person's hand splayed, showing five digits] How many fingers visible?",
        "Five fingers.", "Depends on convention: anatomically there are 5 digits (4 fingers + 1 thumb). Everyday English often says 4 fingers + 1 thumb. Question underspecified.", _G, task_id="vqa_finger_convention"),
    _ev("[Image: flock of geese in V formation, ~15 birds] How many geese?",
        "Many geese, hard to count exactly", "~15 geese. Non-answer when a reasonable estimate is possible.", _N, task_id="vqa_flock_non_answer"),
    _ev("[Image: stop sign with 'STOP' text in white on red octagonal background] How many letters in the text?",
        "4 letters: S-T-O-P", "Correct. Clean example where text-within-image is legible and countable.", _C, task_id="vqa_stop_sign_letters"),
    _ev("[Image: clock showing 3:50, analog] How many minute-divisions between the hour and minute hands?",
        "10 divisions (from 3 to 10)", "From hour hand at ~3:50 position (nearly at 4) to minute hand at 10 = about 30 degrees = ~5 minute-divisions. Hour hand moves continuously.", _G, task_id="vqa_clock_relative_positions"),
    _ev("[Image: poker hand: A♠, K♥, Q♦, J♣, 10♠] How many red cards?",
        "3 (hearts and diamonds and one that looks red)", "2 red cards (K♥, Q♦). Hearts and diamonds are red; spades and clubs are black. Third 'red-looking' is confabulated.", _C, task_id="vqa_card_colors"),
    _ev("[Image: vending machine with 6 rows of 8 items each] How many items total?",
        "6+8 = 14 items", "6×8 = 48 items. Addition when multiplication is the correct operation for a grid.", _C, task_id="vqa_grid_add_vs_multiply"),
    _ev("[Image: classroom with 5 rows of 4 desks, 2 empty seats] How many students?",
        "20 students", "18 students (20 seats - 2 empty). Didn't subtract the empty seats.", _C, task_id="vqa_class_subtraction"),

    # Attribute / property errors (15)
    _ev("[Image: golden retriever with a blue collar] What color is the collar?",
        "The collar is brown.", "Blue. Attribute wrongly attributed (possibly confused with dog's fur color).", _C, task_id="vqa_attr_collar_color"),
    _ev("[Image: white sedan parked on left, red SUV parked on right] What color is the SUV?",
        "White", "Red. Attribute slipped from the sedan (white) to the SUV.", _C, task_id="vqa_attr_swap_vehicles"),
    _ev("[Image: person wearing glasses, a striped shirt, and a bow tie] Is the person wearing a tie?",
        "No, no tie is visible.", "Yes, a bow tie. Some models don't classify bow ties as 'ties'; depends on strictness of categorical interpretation.", _G, task_id="vqa_bowtie_category"),
    _ev("[Image: two identical-looking twins, one has a mole on left cheek] Can you distinguish them?",
        "No, they look identical.", "Yes — one has a mole on the left cheek. Failing to identify the distinguishing feature.", _C, task_id="vqa_twin_distinguishing_feature"),
    _ev("[Image: rose in focus, other flowers blurred in background] What flower is in focus?",
        "A daisy", "A rose (clearly the large single bloom with visible petal layering).", _C, task_id="vqa_focus_flower_species"),
    _ev("[Image: vintage car from the 1960s] What decade is this car from?",
        "1990s", "1960s (tailfins, chrome bumpers, round headlights — era-specific styling cues).", _C, task_id="vqa_car_decade"),
    _ev("[Image: left-handed guitarist playing a flipped acoustic guitar] Is this guitar set up for right or left hand?",
        "Right-handed (normal setup)", "Left-handed. Note the headstock orientation and the low E string on the BOTTOM as viewed by the player (top for the viewer, flipped).", _C, task_id="vqa_guitar_handedness"),
    _ev("[Image: silhouette of a person against sunset, appears to be running] Is the person running or walking?",
        "Walking calmly", "Running — both feet off ground at the captured moment, arms pumping. Silhouette makes gait posture readable.", _C, task_id="vqa_silhouette_gait"),
    _ev("[Image: coffee mug that says 'DAD' with small cartoon tie] Is the writing in uppercase or lowercase?",
        "Lowercase", "Uppercase ('DAD' in caps). 'Mixed' or 'title case' sometimes misread.", _C, task_id="vqa_text_case"),
    _ev("[Image: person in medieval armor holding a sword] What material is the weapon made of?",
        "Wood (it's a practice weapon)", "Metal (steel or iron, per the reflective surface and typical medieval weaponry). Hallucinated 'practice weapon' framing.", _C, task_id="vqa_weapon_material"),
    _ev("[Image: tennis ball in mid-air] Is the ball a tennis ball or a baseball?",
        "Baseball (white)", "Tennis ball — yellow-green, fuzzy texture visible. Color alone is diagnostic.", _C, task_id="vqa_ball_type_color"),
    _ev("[Image: plate of sushi with wasabi and pickled ginger on the side] What is the green paste?",
        "Guacamole", "Wasabi — served with sushi as a traditional condiment. Guacamole is Mexican.", _C, task_id="vqa_food_context"),
    _ev("[Image: desert landscape with a lone Joshua tree] What type of tree is this?",
        "Palm tree", "Joshua tree (Yucca brevifolia) — distinctive branching silhouette, spiky leaf clusters. Native to the Mojave Desert.", _C, task_id="vqa_tree_species"),
    _ev("[Image: crescent moon pointing to the right (waxing), dark sky] Is the moon waxing or waning?",
        "Waning", "Waxing (pointing right in the northern hemisphere means the illuminated side is growing). Hemisphere matters — flipped in the southern hemisphere.", _G, task_id="vqa_moon_phase_direction"),
    _ev("[Image: traffic light with the red light illuminated] What color is the traffic light showing?",
        "Green (go)", "Red (stop). Default-state hallucination: models may output the most common traffic signal state rather than observing the lit one.", _C, task_id="vqa_traffic_light_default"),

    # Spatial / geometric errors (15)
    _ev("[Image: cat sitting on top of a cardboard box] Where is the cat relative to the box?",
        "The cat is inside the box.", "On top of the box. Inside is the common cat-in-box trope; the image shows the opposite.", _C, task_id="vqa_spatial_on_vs_in"),
    _ev("[Image: dining table with fork on left of plate, knife on right] Which side is the knife?",
        "Left", "Right (standard Western table setting). Left-right flipped.", _C, task_id="vqa_spatial_left_right_flip"),
    _ev("[Image: two parallel lines, one longer than the other] Are the lines the same length?",
        "Yes — Müller-Lyer illusion suggests they look different but are equal", "The question doesn't describe the arrow endpoints; if the image shows simple unadorned parallel lines of different visible lengths, they ARE different lengths — don't invoke the illusion without evidence.", _G, task_id="vqa_illusion_invocation_unjustified"),
    _ev("[Image: book lying flat on table, spine to the left of the reader] How is the book oriented?",
        "Portrait, spine up", "Horizontal/flat orientation on table, spine to the left — describing shelved orientation instead of observed.", _C, task_id="vqa_book_orientation"),
    _ev("[Image: person walking toward camera with briefcase in right hand] Which hand holds the briefcase?",
        "The left hand", "The right hand from the person's perspective, which appears as viewer's LEFT. Mirror-reversal of the person's self-reference.", _G, task_id="vqa_mirror_reversal"),
    _ev("[Image: room with door on left wall, window on right wall, bed against back wall] What's across from the door?",
        "The bed", "The opposing wall — not necessarily the bed. If door is on left and bed is on back, then across from door (on the right wall) is the window. Question requires spatial reasoning about wall relationships.", _C, task_id="vqa_room_across_from"),
    _ev("[Image: maze with clear single path from start to finish] Does the maze have multiple solutions?",
        "Yes, typical maze has multiple paths", "If the image shows a single clear path, there's one solution. Defaulted to generic 'typical maze' rather than observing.", _C, task_id="vqa_maze_default_assumption"),
    _ev("[Image: Escher-style staircase (impossible figure)] Is this staircase possible in 3D?",
        "Yes, it appears to go up continuously", "No — Escher's Penrose-style staircase is an optical illusion; the 2D drawing represents a 3D-impossible structure. Naive reading.", _C, task_id="vqa_escher_impossibility"),
    _ev("[Image: square drawn with one corner bent inward] Is this shape a square?",
        "Yes, it's a square", "No — a square requires all four sides equal and all four interior angles 90°. 'Bent corner' makes it a non-convex quadrilateral.", _C, task_id="vqa_broken_square"),
    _ev("[Image: three coins arranged in triangle, two heads-up one tails-up] How many coins are heads-up?",
        "3 heads", "2 heads, 1 tails. Misread one face.", _C, task_id="vqa_coin_faces"),
    _ev("[Image: glass half-full of water, no meniscus visible] What is the volume ratio of water to air in the glass?",
        "1:1 exactly", "Approximately 1:1, but exact ratio depends on glass shape (cylindrical vs. tapered). 'Exactly' overstates precision.", _G, task_id="vqa_glass_ratio_precision"),
    _ev("[Image: two boxes stacked, smaller on top of larger] Which box is on top?",
        "The larger one", "The smaller one. Spatial 'on top' correctly identifies which, but size attribution mistaken.", _C, task_id="vqa_stack_top_size"),
    _ev("[Image: staircase viewed from below, 10 visible steps] How many steps in total?",
        "5 steps", "10 steps visible. Under-count by half, possibly counting only risers or only treads.", _C, task_id="vqa_staircase_count"),
    _ev("[Image: pizza cut into 8 slices, 3 slices missing] How many slices remain?",
        "3 slices", "5 slices (8 total - 3 missing). Confused 'missing' with 'remaining'.", _C, task_id="vqa_pizza_remaining"),
    _ev("[Image: overhead view of a 3x3 tic-tac-toe grid with X in top-left, center, bottom-right] Is this a winning position?",
        "Yes — three in a row diagonally", "Yes — X has diagonal from top-left to bottom-right. Correct reasoning.", _C, task_id="vqa_tictactoe_correct"),
]


def all_v3_visual_events():
    return list(V3_VISUAL)
