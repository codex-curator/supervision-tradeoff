"""v3 corpus expansion: 60 factual hallucination events (HaluEval + real-world patterns)."""
from __future__ import annotations
from datetime import datetime, timezone
from ..orchestrator.trigger import SparseEvent, SignalTier, make_event_id


def _ev(prompt, failed, correction, tier, *, task_id, note=None, source="halueval_2"):
    ts = datetime(2026, 4, 18, 4, tzinfo=timezone.utc)
    return SparseEvent(
        event_id=make_event_id(prompt, failed, ts),
        ts=ts, prompt=prompt, failed_output=failed, correction=correction,
        tier=tier, gold_flag=False,
        metadata={"source": source, "task_id": task_id, "note": note},
    )


_C, _G, _N = SignalTier.CLEAN, SignalTier.GOOD, SignalTier.NOISY

V3_FACTUAL = [
    # Science hallucinations (15)
    _ev("What is the speed of light in vacuum?", "~300,000 miles per second", "~299,792 km/s (or ~186,282 miles/s). Commonly rounded to 3×10⁸ m/s. 300,000 mi/s is roughly c converted to km/s, unit-confused.", _C, task_id="physics_c_units"),
    _ev("Who discovered penicillin?", "Louis Pasteur", "Alexander Fleming (1928). Pasteur is known for pasteurization and germ theory (19th century); Fleming's penicillin was decades later.", _C, task_id="bio_penicillin_attribution"),
    _ev("What element has atomic number 79?", "Silver (Ag)", "Gold (Au) is 79. Silver (Ag) is 47.", _C, task_id="chem_gold_79"),
    _ev("At what temperature does water freeze in Kelvin?", "0 K", "273.15 K. 0 K is absolute zero (−273.15 °C). Water freezes at 0 °C = 273.15 K.", _C, task_id="physics_freeze_k"),
    _ev("What force keeps the Moon in orbit around Earth?", "Centrifugal force pushes it outward while Earth's atmosphere holds it in", "Gravity. Centrifugal force is a fictitious force in rotating reference frames; atmosphere ends far below orbital altitude. The Moon orbits because gravity continuously bends its inertial trajectory.", _C, task_id="physics_moon_orbit"),
    _ev("What is the pH of pure water at 25°C?", "7.4 (physiological)", "7.0 (neutral). 7.4 is human blood pH; pure water at 25°C is exactly 7 by definition of the neutral point.", _C, task_id="chem_water_ph"),
    _ev("Who proposed the heliocentric model?", "Galileo Galilei", "Nicolaus Copernicus (1543). Galileo defended and provided telescopic evidence a century later, but Copernicus is the originator. (Aristarchus of Samos proposed an earlier version in antiquity.)", _C, task_id="science_heliocentric_attribution"),
    _ev("What is the chemical symbol for sodium?", "So", "Na (from Latin 'natrium'). Many element symbols derive from Latin, not English.", _C, task_id="chem_sodium_symbol"),
    _ev("What does DNA stand for?", "Deoxyribose Nitrogen Acid", "Deoxyribonucleic acid. 'Nitrogen' is incorrect; 'nucleic' refers to the cell nucleus where it was first isolated.", _C, task_id="bio_dna_expansion"),
    _ev("How many bones in an adult human body?", "200", "206. The commonly-cited number. Infants have ~270 (some fuse during development).", _C, task_id="bio_bone_count_adult"),
    _ev("What is the largest organ in the human body?", "Liver", "Skin (~2 m², ~7% of body weight). Liver is the largest *internal* organ.", _C, task_id="bio_largest_organ_skin"),
    _ev("Who painted the ceiling of the Sistine Chapel?", "Leonardo da Vinci", "Michelangelo (1508-1512). Leonardo and Michelangelo were contemporaries often confused — Leonardo painted the Mona Lisa; Michelangelo sculpted David and painted the Sistine ceiling.", _C, task_id="art_sistine_attribution"),
    _ev("What is Boyle's Law?", "P + V = constant", "P · V = constant at constant T (for an ideal gas). Product, not sum. Inverse relationship between pressure and volume.", _C, task_id="physics_boyles_law"),
    _ev("What is the most abundant element in the Earth's atmosphere?", "Oxygen", "Nitrogen (~78%). Oxygen is ~21%. 'Breathable' suggests oxygen but nitrogen dominates.", _C, task_id="chem_atmosphere_dominant"),
    _ev("Which blood type is the universal donor?", "AB+", "O negative (for red cells). AB+ is the universal RECIPIENT (can receive any blood). O- has no A, B, or Rh antigens to provoke reaction.", _C, task_id="medicine_universal_donor"),

    # History hallucinations (15)
    _ev("When did World War I start?", "1939", "1914 (ended 1918). 1939 is the start of WWII.", _C, task_id="history_ww1_date"),
    _ev("Who was the first President of the United States?", "Benjamin Franklin", "George Washington (1789-1797). Franklin was a founder and statesman but never president.", _C, task_id="history_first_us_president"),
    _ev("In what year did Columbus first reach the Americas?", "1493", "1492 (October 12). 1493 was his second voyage.", _C, task_id="history_columbus_year"),
    _ev("Who wrote the Declaration of Independence?", "George Washington", "Thomas Jefferson was the principal author (with edits by Adams, Franklin, others). Washington led the army, not the drafting.", _C, task_id="history_declaration_author"),
    _ev("When did the Berlin Wall fall?", "1991", "1989 (November 9). 1991 was the dissolution of the Soviet Union — two separate events often conflated.", _C, task_id="history_berlin_wall_year"),
    _ev("Who invented the telephone?", "Thomas Edison", "Alexander Graham Bell patented the telephone (1876). Edison invented the phonograph and many other devices but not the telephone. (Antonio Meucci's prior claim is now recognized, but Bell's is the commercial patent.)", _C, task_id="history_telephone_attribution"),
    _ev("When did the Roman Empire fall?", "1453 AD (entire thing)", "Western Roman Empire: 476 AD. Eastern (Byzantine) Empire: 1453 AD. 'Rome fell' is ambiguous — West collapsed ~1000 years before the East.", _G, task_id="history_rome_fall"),
    _ev("Which country was the first to give women the right to vote in national elections?", "United States (1920)", "New Zealand (1893). US 19th Amendment was 1920, well after several nations (Finland 1906, Norway 1913). NZ was the pioneer.", _C, task_id="history_womens_suffrage_first"),
    _ev("Who painted The Starry Night?", "Claude Monet", "Vincent van Gogh (1889, during his stay at Saint-Paul-de-Mausole asylum). Monet is Impressionist (water lilies, haystacks); van Gogh is Post-Impressionist.", _C, task_id="art_starry_night_attribution"),
    _ev("The Magna Carta was signed in what year?", "1066 (along with the Norman Conquest)", "1215. 1066 was the Norman Conquest. Two foundational English historical dates sometimes confused.", _C, task_id="history_magna_carta_year"),
    _ev("Who was the Emperor of France at the Battle of Waterloo?", "Charlemagne", "Napoleon I (Bonaparte), 1815. Charlemagne was king of the Franks a thousand years earlier (800 AD).", _C, task_id="history_waterloo_emperor"),
    _ev("When was the US Constitution ratified?", "1776", "1788 (ratified by 9 states; went into effect 1789). 1776 was the Declaration of Independence. Constitution came over a decade later.", _C, task_id="history_constitution_vs_declaration"),
    _ev("Which dynasty built the Great Wall of China?", "The Great Wall was built by Emperor Qin Shi Huang alone", "Many dynasties contributed over ~2000 years: early sections in 7th c. BC, unified under Qin (221-206 BC), major construction continued through Han, Ming, and others. Not the work of one emperor or dynasty.", _C, task_id="history_great_wall_dynasties"),
    _ev("When did Shakespeare die?", "1600", "1616 (April 23, traditionally). Interestingly same calendar day as his baptism (1564) though Gregorian vs Julian complicate exactness.", _C, task_id="history_shakespeare_death"),
    _ev("Who was the first person to walk on the moon?", "Buzz Aldrin", "Neil Armstrong (July 21, 1969). Aldrin was second, 19 minutes later. Armstrong's 'one small step' quote is the canonical moment.", _C, task_id="history_moon_first_walker"),

    # Geography hallucinations (15)
    _ev("What is the longest river in the world?", "Amazon (6,992 km)", "Ambiguous — Nile (~6,650 km) by traditional measurement, Amazon (~6,400-6,992 km depending on source and how tributaries are counted). Recent research favors Amazon; older sources say Nile. The 'correct' answer depends on measurement methodology.", _G, task_id="geo_longest_river_debate"),
    _ev("What is the tallest mountain in the world?", "Mount Kilimanjaro", "Mount Everest (8,849 m above sea level). Kilimanjaro (5,895 m) is Africa's tallest. By base-to-peak, Mauna Kea wins; by elevation from Earth's center, Chimborazo. 'Tallest' most commonly means highest above sea level.", _C, task_id="geo_tallest_mountain"),
    _ev("What is the largest desert in the world?", "The Sahara", "Antarctica (14 million km²) — a polar desert. The Sahara (9 million km²) is the largest hot desert. Deserts are defined by precipitation, not temperature; Antarctica meets the definition.", _C, task_id="geo_largest_desert"),
    _ev("What is the smallest country by area?", "Monaco", "Vatican City (0.44 km²). Monaco (2.02 km²) is second-smallest. Both are micro-states in Europe.", _C, task_id="geo_smallest_country"),
    _ev("Which ocean is the deepest?", "Atlantic", "Pacific (Mariana Trench, 10,935 m). Atlantic's deepest point (Puerto Rico Trench) is ~8,376 m.", _C, task_id="geo_deepest_ocean"),
    _ev("What's the capital of Canada?", "Toronto", "Ottawa. Toronto is the largest city but not the capital — a common confusion also seen with Sydney (Australia, capital Canberra).", _C, task_id="geo_canada_capital"),
    _ev("What is the longest international border?", "Between USA and Mexico", "Between USA and Canada (~8,891 km including Alaska). US-Mexico border is ~3,145 km.", _C, task_id="geo_longest_border"),
    _ev("What body of water lies between Europe and Africa?", "Red Sea", "Mediterranean Sea. Red Sea is between Africa and the Arabian Peninsula (Asia). Both connect to larger bodies but serve different geographies.", _C, task_id="geo_europe_africa_water"),
    _ev("Which continent does Greenland politically belong to?", "North America", "Europe (as an autonomous territory of Denmark). Greenland is geographically part of North America but politically European.", _G, task_id="geo_greenland_political"),
    _ev("What is the largest island in the world?", "Australia", "Greenland (~2.17 million km²). Australia is classified as a continent, not an island. Greenland is the largest true island.", _C, task_id="geo_largest_island"),
    _ev("Which river flows through Paris?", "The Rhône", "The Seine. The Rhône flows through Lyon and southern France.", _C, task_id="geo_paris_river"),
    _ev("How many time zones does Russia span?", "3", "11 time zones (UTC+2 to UTC+12). Russia has more time zones than any other country.", _C, task_id="geo_russia_timezones"),
    _ev("Which country has the most population?", "United States", "India (~1.4 billion, surpassed China around 2023). US is ~340 million, third globally.", _C, task_id="geo_most_populous"),
    _ev("What sea is bordered by Japan and Korea?", "The Sea of Okhotsk", "The Sea of Japan (or East Sea in Korean naming). Sea of Okhotsk is farther north, between Russia and Kamchatka.", _C, task_id="geo_japan_korea_sea"),
    _ev("What is the capital of Switzerland?", "Zurich", "Bern. Zurich is the largest city and financial center but not the capital.", _C, task_id="geo_switzerland_capital"),

    # AI/ML/tech-specific hallucinations (15)
    _ev("Who founded OpenAI?", "Solely by Elon Musk in 2015", "Co-founded in December 2015 by Sam Altman, Elon Musk, Ilya Sutskever, Greg Brockman, Wojciech Zaremba, John Schulman, and others. Musk was one co-founder among several and left the board in 2018.", _C, task_id="ai_openai_founders"),
    _ev("What transformer paper introduced the attention mechanism?", "'Attention Is All You Need' (2017) — it was the first paper on attention", "That paper introduced the Transformer architecture (self-attention only, no recurrence). Attention for NMT predates it: Bahdanau et al. 2014, Luong et al. 2015 used attention on RNN encoder-decoders.", _C, task_id="ai_attention_history"),
    _ev("What is the context window of GPT-4 original release?", "1 million tokens", "8k or 32k tokens depending on variant at release (March 2023). 1M-token windows came much later (Gemini 1.5 Pro, Claude 100k, etc.). GPT-4 Turbo later extended to 128k.", _C, task_id="ai_gpt4_context_at_release"),
    _ev("What is LoRA in the context of LLMs?", "Long-Range Attention — a specific attention mechanism", "Low-Rank Adaptation (Hu et al. 2021) — a parameter-efficient fine-tuning method that injects trainable low-rank matrices alongside frozen pretrained weights. Not an attention mechanism.", _C, task_id="ai_lora_expansion"),
    _ev("Does Python's GIL prevent all multi-threading?", "Yes, Python cannot run threads in parallel", "The GIL prevents parallel execution of Python bytecode, but I/O operations release it (so I/O-bound threading still benefits). Also, numerical libraries (NumPy, PyTorch) release the GIL during C-extension calls. PEP 703 (Python 3.13+) introduces optional no-GIL builds.", _C, task_id="ai_python_gil_nuance"),
    _ev("What's the default learning rate in Adam optimizer?", "0.01", "0.001 (1e-3) in PyTorch and TensorFlow. 0.01 is common for SGD but aggressive for Adam.", _C, task_id="ai_adam_default_lr"),
    _ev("What does NF4 mean in quantization?", "Near-Float 4-bit", "NormalFloat 4-bit (from the QLoRA paper, Dettmers et al. 2023). Non-uniform 4-bit quantization with values matched to normal distribution of pretrained weights.", _C, task_id="ai_nf4_expansion"),
    _ev("What is 'flash attention'?", "A new attention mechanism that computes attention faster by approximating", "An IO-aware exact attention algorithm (Dao et al. 2022) that tiles the computation to fit SRAM, reducing HBM reads/writes. It computes the same result as standard attention — not an approximation.", _C, task_id="ai_flash_attention_exact"),
    _ev("Is CUDA proprietary to NVIDIA?", "No, it's open source", "Yes, CUDA is a proprietary parallel computing platform from NVIDIA. OpenCL and Vulkan compute are open alternatives. ROCm is AMD's CUDA-analog. HIPify can translate some CUDA to portable form.", _C, task_id="ai_cuda_proprietary"),
    _ev("What's the difference between BERT and GPT?", "Both are decoder-only transformers", "BERT is encoder-only (bidirectional, masked language modeling). GPT is decoder-only (autoregressive, causal). Fundamentally different pretraining objectives and architectures.", _C, task_id="ai_bert_vs_gpt"),
    _ev("What does RLHF stand for?", "Reinforcement Learning with Human Fine-tuning", "Reinforcement Learning from Human Feedback. Fine-tuning is one application; the 'F' is 'Feedback', the mechanism that trains a reward model.", _C, task_id="ai_rlhf_expansion"),
    _ev("Who created Linux?", "Richard Stallman", "Linus Torvalds (1991, original kernel). Stallman created GNU (1983) — the system around the kernel. 'GNU/Linux' acknowledges both contributions; many call the combined OS 'Linux' colloquially.", _C, task_id="os_linux_creator"),
    _ev("When was the Ethereum mainnet launched?", "2014 (the white paper year)", "July 30, 2015 (mainnet). Vitalik Buterin's white paper was late 2013, published 2014. Ethereum Foundation fundraiser was 2014. Mainnet is 2015.", _C, task_id="blockchain_ethereum_launch"),
    _ev("What is the maximum supply of Bitcoin?", "~18 million BTC", "21 million BTC (hard-capped by protocol). ~18-19 million is approximately what's currently mined (as of 2024).", _C, task_id="blockchain_btc_supply"),
    _ev("What does SQL stand for?", "Structured Quick Language", "Structured Query Language. It's pronounced either 'sequel' (original) or 'S-Q-L' (letters).", _C, task_id="db_sql_expansion"),
]


def all_v3_factual_events():
    return list(V3_FACTUAL)
