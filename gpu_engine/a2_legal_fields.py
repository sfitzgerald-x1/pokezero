"""Legality checker for nature, EVs, IVs and gender of Gen 3 Random Battle sets (stdlib only).

Rules from the pinned December Showdown Gen 3 Random Battle generator (commit 24c80eef,
``data/random-battles/gen3/teams.ts``, ``data/random-battles/gen9/teams.ts``, ``data/typechart.ts``,
``sim/pokemon.ts``) and the registered gender policy (``gpu_engine/gender_policy.cjs``):

1. **Nature (``LEGAL_NATURE``)**:
   ``data/random-battles/gen3/teams.ts:614-627`` sets no ``nature`` field on generated sets
   (Showdown's ``Pokemon`` constructor defaults an absent or empty nature to neutral ``Serious``).
   This checker requires ``nature`` to be absent (or ``None`` / ``""``); any explicit nature
   value (such as ``"Adamant"``, ``"Hardy"``, or ``"Serious"``) is refused with ``LEGAL_NATURE``.

2. **EVs (``LEGAL_EVS``)**:
   ``data/random-battles/gen3/teams.ts:534,574-608`` starts every set at
   ``{hp: 85, atk: 85, def: 85, spa: 85, spd: 85, spe: 85}``, then applies:
   - First optimal-HP loop (lines 574-589, while ``evs.hp > 1``, decrementing by 4):
     * ``substitute`` + (``flail`` or ``reversal``): stop when ``hp % 4 > 0``;
     * else ``substitute`` + pinch berry (``Salac Berry`` / ``Petaya Berry`` / ``Liechi Berry``):
       stop when ``hp % 4 == 0``;
     * else ``bellydrum``: stop when ``hp % 2 > 0``.
   - Confusion-damage minimization (lines 592-595): if ``counter.get('Physical') == 0`` (moves
     with ``damage`` or ``damageCallback`` such as Seismic Toss, Counter, Mirror Coat count under
     ``damage``, not ``Physical``; see ``data/random-battles/gen9/teams.ts:406-413``) and
     ``transform`` is not in the moveset, set ``evs.atk = 0``.
   - Second optimal-HP block (lines 598-608):
     * ``substitute`` + (``endeavor``, ``flail``, or ``reversal``): if ``hp % 4 == 0``, ``evs.hp -= 4``;
     * else ``substitute`` + pinch berry: while ``hp % 4 > 0``, ``evs.hp -= 4``.

3. **IVs (``LEGAL_IVS``)**:
   ``data/random-battles/gen3/teams.ts:535,555-571,592-595`` starts every set at all 31s, then:
   - If the moveset has ``hiddenpower<type>``, overwrites the stats in ``Dex.types.get(type).HPivs``
     (``data/typechart.ts``);
   - If ``counter.get('Physical') == 0`` and ``transform`` is not in the moveset, sets
     ``ivs.atk = (ivs.atk or 31) - 28`` when Hidden Power is present (yielding 2 for 30, 3 for 31),
     otherwise ``0``.

4. **Gender (``LEGAL_GENDER``)**:
   ``data/random-battles/gen3/teams.ts:618`` emits ``gender: species.gender`` (``"M"``, ``"F"``,
   or ``"N"`` for fixed-sex species; ``""`` for mixed-sex species). Under the registered gender
   policy (``pokezero.gen3-gender-policy.v1``, ``gpu_engine/gender_policy.cjs``):
   - Fixed-sex species (``species.gender`` in ``{"M", "F", "N"}``): ``gender`` must be absent /
     ``None`` / ``""`` (which Showdown and the gender policy resolve to the fixed gender) or equal
     to that exact fixed gender.
   - Mixed-sex species (``species.gender == ""``; every Gen 3 mixed-sex species has both
     ``genderRatio.M > 0`` and ``genderRatio.F > 0``, and Showdown/policy draws fairly from
     ``{"M", "F"}``): ``gender`` must be absent / ``None`` / ``""``, ``"M"``, or ``"F"``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

PIN_COMMIT = "24c80eef"
STATS: tuple[str, ...] = ("hp", "atk", "def", "spa", "spd", "spe")
STAT_KEYS: frozenset[str] = frozenset(STATS)
PINCH_BERRIES: frozenset[str] = frozenset({"salacberry", "petayaberry", "liechiberry"})
PHYSICAL_TYPES: frozenset[str] = frozenset({
    "bug", "fighting", "flying", "ghost", "ground", "normal", "poison", "rock", "steel",
})

LEGAL_NATURE = "LEGAL_NATURE"
LEGAL_EVS = "LEGAL_EVS"
LEGAL_IVS = "LEGAL_IVS"
LEGAL_GENDER = "LEGAL_GENDER"

# Exact Dex.mod('gen3') Hidden Power IV overrides (data/typechart.ts, pin 24c80eef).
HIDDEN_POWER_IVS: dict[str, dict[str, int]] = {
    'bug': {'atk': 30, 'def': 30, 'spd': 30}, 'dark': {},
    'dragon': {'atk': 30}, 'electric': {'spa': 30},
    'fighting': {'def': 30, 'spa': 30, 'spd': 30, 'spe': 30}, 'fire': {'atk': 30, 'spa': 30, 'spe': 30},
    'flying': {'atk': 30, 'def': 30, 'hp': 30, 'spa': 30, 'spd': 30}, 'ghost': {'def': 30, 'spd': 30},
    'grass': {'atk': 30, 'spa': 30}, 'ground': {'spa': 30, 'spd': 30},
    'ice': {'atk': 30, 'def': 30}, 'poison': {'def': 30, 'spa': 30, 'spd': 30},
    'psychic': {'atk': 30, 'spe': 30}, 'rock': {'def': 30, 'spd': 30, 'spe': 30},
    'steel': {'spd': 30}, 'water': {'atk': 30, 'def': 30, 'spa': 30},
}

# Exact Dex.mod('gen3') species (base_hp, fixed_gender) for all Gen 3 species (pin 24c80eef).
SPECIES_INFO: dict[str, tuple[int, str]] = {
    'abra': (25, ''), 'absol': (65, ''), 'aerodactyl': (80, ''), 'aggron': (70, ''),
    'aipom': (55, ''), 'alakazam': (55, ''), 'altaria': (75, ''), 'ampharos': (90, ''),
    'anorith': (45, ''), 'arbok': (60, ''), 'arcanine': (90, ''), 'ariados': (70, ''),
    'armaldo': (75, ''), 'aron': (50, ''), 'articuno': (90, 'N'), 'azumarill': (100, ''),
    'azurill': (50, ''), 'bagon': (45, ''), 'baltoy': (40, 'N'), 'banette': (64, ''),
    'barboach': (50, ''), 'bayleef': (60, ''), 'beautifly': (60, ''), 'beedrill': (65, ''),
    'beldum': (40, 'N'), 'bellossom': (75, ''), 'bellsprout': (50, ''), 'blastoise': (79, ''),
    'blaziken': (80, ''), 'blissey': (255, 'F'), 'breloom': (60, ''), 'bulbasaur': (45, ''),
    'butterfree': (60, ''), 'cacnea': (50, ''), 'cacturne': (70, ''), 'camerupt': (70, ''),
    'carvanha': (45, ''), 'cascoon': (50, ''), 'castform': (70, ''), 'castformrainy': (70, ''),
    'castformsnowy': (70, ''), 'castformsunny': (70, ''), 'caterpie': (45, ''), 'celebi': (100, 'N'),
    'chansey': (250, 'F'), 'charizard': (78, ''), 'charmander': (39, ''), 'charmeleon': (58, ''),
    'chikorita': (45, ''), 'chimecho': (65, ''), 'chinchou': (75, ''), 'clamperl': (35, ''),
    'claydol': (60, 'N'), 'clefable': (95, ''), 'clefairy': (70, ''), 'cleffa': (50, ''),
    'cloyster': (50, ''), 'combusken': (60, ''), 'corphish': (43, ''), 'corsola': (55, ''),
    'cradily': (86, ''), 'crawdaunt': (63, ''), 'crobat': (85, ''), 'croconaw': (65, ''),
    'cubone': (50, ''), 'cyndaquil': (39, ''), 'delcatty': (70, ''), 'delibird': (45, ''),
    'deoxys': (50, 'N'), 'deoxysattack': (50, 'N'), 'deoxysdefense': (50, 'N'), 'deoxysspeed': (50, 'N'),
    'dewgong': (90, ''), 'diglett': (10, ''), 'ditto': (48, 'N'), 'dodrio': (60, ''),
    'doduo': (35, ''), 'donphan': (90, ''), 'dragonair': (61, ''), 'dragonite': (91, ''),
    'dratini': (41, ''), 'drowzee': (60, ''), 'dugtrio': (35, ''), 'dunsparce': (100, ''),
    'dusclops': (40, ''), 'duskull': (20, ''), 'dustox': (60, ''), 'eevee': (55, ''),
    'ekans': (35, ''), 'electabuzz': (65, ''), 'electrike': (40, ''), 'electrode': (60, 'N'),
    'elekid': (45, ''), 'entei': (115, 'N'), 'espeon': (65, ''), 'exeggcute': (60, ''),
    'exeggutor': (95, ''), 'exploud': (104, ''), 'farfetchd': (52, ''), 'fearow': (65, ''),
    'feebas': (20, ''), 'feraligatr': (85, ''), 'flaaffy': (70, ''), 'flareon': (65, ''),
    'flygon': (80, ''), 'forretress': (75, ''), 'furret': (85, ''), 'gardevoir': (68, ''),
    'gastly': (30, ''), 'gengar': (60, ''), 'geodude': (40, ''), 'girafarig': (70, ''),
    'glalie': (80, ''), 'gligar': (65, ''), 'gloom': (60, ''), 'golbat': (75, ''),
    'goldeen': (45, ''), 'golduck': (80, ''), 'golem': (80, ''), 'gorebyss': (55, ''),
    'granbull': (90, ''), 'graveler': (55, ''), 'grimer': (80, ''), 'groudon': (100, 'N'),
    'grovyle': (50, ''), 'growlithe': (55, ''), 'grumpig': (80, ''), 'gulpin': (70, ''),
    'gyarados': (95, ''), 'hariyama': (144, ''), 'haunter': (45, ''), 'heracross': (80, ''),
    'hitmonchan': (50, 'M'), 'hitmonlee': (50, 'M'), 'hitmontop': (50, 'M'), 'hooh': (106, 'N'),
    'hoothoot': (60, ''), 'hoppip': (35, ''), 'horsea': (30, ''), 'houndoom': (75, ''),
    'houndour': (45, ''), 'huntail': (55, ''), 'hypno': (85, ''), 'igglybuff': (90, ''),
    'illumise': (65, 'F'), 'ivysaur': (60, ''), 'jigglypuff': (115, ''), 'jirachi': (100, 'N'),
    'jolteon': (65, ''), 'jumpluff': (75, ''), 'jynx': (65, 'F'), 'kabuto': (30, ''),
    'kabutops': (60, ''), 'kadabra': (40, ''), 'kakuna': (45, ''), 'kangaskhan': (105, 'F'),
    'kecleon': (60, ''), 'kingdra': (75, ''), 'kingler': (55, ''), 'kirlia': (38, ''),
    'koffing': (40, ''), 'krabby': (30, ''), 'kyogre': (100, 'N'), 'lairon': (60, ''),
    'lanturn': (125, ''), 'lapras': (130, ''), 'larvitar': (50, ''), 'latias': (80, 'F'),
    'latios': (80, 'M'), 'ledian': (55, ''), 'ledyba': (40, ''), 'lickitung': (90, ''),
    'lileep': (66, ''), 'linoone': (78, ''), 'lombre': (60, ''), 'lotad': (40, ''),
    'loudred': (84, ''), 'ludicolo': (80, ''), 'lugia': (106, 'N'), 'lunatone': (70, 'N'),
    'luvdisc': (43, ''), 'machamp': (90, ''), 'machoke': (80, ''), 'machop': (70, ''),
    'magby': (45, ''), 'magcargo': (50, ''), 'magikarp': (20, ''), 'magmar': (65, ''),
    'magnemite': (25, 'N'), 'magneton': (50, 'N'), 'makuhita': (72, ''), 'manectric': (70, ''),
    'mankey': (40, ''), 'mantine': (65, ''), 'mareep': (55, ''), 'marill': (70, ''),
    'marowak': (60, ''), 'marshtomp': (70, ''), 'masquerain': (70, ''), 'mawile': (50, ''),
    'medicham': (60, ''), 'meditite': (30, ''), 'meganium': (80, ''), 'meowth': (40, ''),
    'metagross': (80, 'N'), 'metang': (60, 'N'), 'metapod': (50, ''), 'mew': (100, 'N'),
    'mewtwo': (106, 'N'), 'mightyena': (70, ''), 'milotic': (95, ''), 'miltank': (95, 'F'),
    'minun': (60, ''), 'misdreavus': (60, ''), 'missingno': (33, ''), 'moltres': (90, 'N'),
    'mrmime': (40, ''), 'mudkip': (50, ''), 'muk': (105, ''), 'murkrow': (60, ''),
    'natu': (40, ''), 'nidoking': (81, 'M'), 'nidoqueen': (90, 'F'), 'nidoranf': (55, 'F'),
    'nidoranm': (46, 'M'), 'nidorina': (70, 'F'), 'nidorino': (61, 'M'), 'nincada': (31, ''),
    'ninetales': (73, ''), 'ninjask': (61, ''), 'noctowl': (100, ''), 'nosepass': (30, ''),
    'numel': (60, ''), 'nuzleaf': (70, ''), 'octillery': (75, ''), 'oddish': (45, ''),
    'omanyte': (35, ''), 'omastar': (70, ''), 'onix': (35, ''), 'paras': (35, ''),
    'parasect': (60, ''), 'pelipper': (60, ''), 'persian': (65, ''), 'phanpy': (90, ''),
    'pichu': (20, ''), 'pidgeot': (83, ''), 'pidgeotto': (63, ''), 'pidgey': (40, ''),
    'pikachu': (35, ''), 'piloswine': (100, ''), 'pineco': (50, ''), 'pinsir': (65, ''),
    'plusle': (60, ''), 'politoed': (90, ''), 'poliwag': (40, ''), 'poliwhirl': (65, ''),
    'poliwrath': (90, ''), 'ponyta': (50, ''), 'poochyena': (35, ''), 'porygon': (65, 'N'),
    'porygon2': (85, 'N'), 'primeape': (65, ''), 'psyduck': (50, ''), 'pupitar': (70, ''),
    'quagsire': (95, ''), 'quilava': (58, ''), 'qwilfish': (65, ''), 'raichu': (60, ''),
    'raikou': (90, 'N'), 'ralts': (28, ''), 'rapidash': (65, ''), 'raticate': (55, ''),
    'rattata': (30, ''), 'rayquaza': (105, 'N'), 'regice': (80, 'N'), 'regirock': (80, 'N'),
    'registeel': (80, 'N'), 'relicanth': (100, ''), 'remoraid': (35, ''), 'rhydon': (105, ''),
    'rhyhorn': (80, ''), 'roselia': (50, ''), 'sableye': (50, ''), 'salamence': (95, ''),
    'sandshrew': (50, ''), 'sandslash': (75, ''), 'sceptile': (70, ''), 'scizor': (70, ''),
    'scyther': (70, ''), 'seadra': (55, ''), 'seaking': (80, ''), 'sealeo': (90, ''),
    'seedot': (40, ''), 'seel': (65, ''), 'sentret': (35, ''), 'seviper': (73, ''),
    'sharpedo': (70, ''), 'shedinja': (1, 'N'), 'shelgon': (65, ''), 'shellder': (30, ''),
    'shiftry': (90, ''), 'shroomish': (60, ''), 'shuckle': (20, ''), 'shuppet': (44, ''),
    'silcoon': (50, ''), 'skarmory': (65, ''), 'skiploom': (55, ''), 'skitty': (50, ''),
    'slaking': (150, ''), 'slakoth': (60, ''), 'slowbro': (95, ''), 'slowking': (95, ''),
    'slowpoke': (90, ''), 'slugma': (40, ''), 'smeargle': (55, ''), 'smoochum': (45, 'F'),
    'sneasel': (55, ''), 'snorlax': (160, ''), 'snorunt': (50, ''), 'snubbull': (60, ''),
    'solrock': (70, 'N'), 'spearow': (40, ''), 'spheal': (70, ''), 'spinarak': (40, ''),
    'spinda': (60, ''), 'spoink': (60, ''), 'squirtle': (44, ''), 'stantler': (73, ''),
    'starmie': (60, 'N'), 'staryu': (30, 'N'), 'steelix': (75, ''), 'sudowoodo': (70, ''),
    'suicune': (100, 'N'), 'sunflora': (75, ''), 'sunkern': (30, ''), 'surskit': (40, ''),
    'swablu': (45, ''), 'swalot': (100, ''), 'swampert': (100, ''), 'swellow': (60, ''),
    'swinub': (50, ''), 'taillow': (40, ''), 'tangela': (65, ''), 'tauros': (75, 'M'),
    'teddiursa': (60, ''), 'tentacool': (40, ''), 'tentacruel': (80, ''), 'togepi': (35, ''),
    'togetic': (55, ''), 'torchic': (45, ''), 'torkoal': (70, ''), 'totodile': (50, ''),
    'trapinch': (45, ''), 'treecko': (40, ''), 'tropius': (99, ''), 'typhlosion': (78, ''),
    'tyranitar': (100, ''), 'tyrogue': (35, 'M'), 'umbreon': (95, ''), 'unown': (48, 'N'),
    'ursaring': (90, ''), 'vaporeon': (130, ''), 'venomoth': (70, ''), 'venonat': (60, ''),
    'venusaur': (80, ''), 'vibrava': (50, ''), 'victreebel': (80, ''), 'vigoroth': (80, ''),
    'vileplume': (75, ''), 'volbeat': (65, 'M'), 'voltorb': (40, 'N'), 'vulpix': (38, ''),
    'wailmer': (130, ''), 'wailord': (170, ''), 'walrein': (110, ''), 'wartortle': (59, ''),
    'weedle': (40, ''), 'weepinbell': (65, ''), 'weezing': (65, ''), 'whiscash': (110, ''),
    'whismur': (64, ''), 'wigglytuff': (140, ''), 'wingull': (40, ''), 'wobbuffet': (190, ''),
    'wooper': (55, ''), 'wurmple': (45, ''), 'wynaut': (95, ''), 'xatu': (65, ''),
    'yanma': (65, ''), 'zangoose': (73, ''), 'zapdos': (90, 'N'), 'zigzagoon': (38, ''),
    'zubat': (40, ''),
}

# Exact Dex.mod('gen3') moves (gen <= 3, pin 24c80eef).
KNOWN_MOVES: frozenset[str] = frozenset({
    'absorb', 'acid', 'acidarmor', 'aerialace', 'aeroblast', 'agility',
    'aircutter', 'amnesia', 'ancientpower', 'armthrust', 'aromatherapy', 'assist',
    'astonish', 'attract', 'aurorabeam', 'barrage', 'barrier', 'batonpass',
    'beatup', 'bellydrum', 'bide', 'bind', 'bite', 'blastburn',
    'blazekick', 'blizzard', 'block', 'bodyslam', 'boneclub', 'bonemerang',
    'bonerush', 'bounce', 'brickbreak', 'bubble', 'bubblebeam', 'bulkup',
    'bulletseed', 'calmmind', 'camouflage', 'charge', 'charm', 'clamp',
    'cometpunch', 'confuseray', 'confusion', 'constrict', 'conversion', 'conversion2',
    'cosmicpower', 'cottonspore', 'counter', 'covet', 'crabhammer', 'crosschop',
    'crunch', 'crushclaw', 'curse', 'cut', 'defensecurl', 'destinybond',
    'detect', 'dig', 'disable', 'dive', 'dizzypunch', 'doomdesire',
    'doubleedge', 'doublekick', 'doubleslap', 'doubleteam', 'dragonbreath', 'dragonclaw',
    'dragondance', 'dragonrage', 'dreameater', 'drillpeck', 'dynamicpunch', 'earthquake',
    'eggbomb', 'ember', 'encore', 'endeavor', 'endure', 'eruption',
    'explosion', 'extrasensory', 'extremespeed', 'facade', 'fakeout', 'faketears',
    'falseswipe', 'featherdance', 'feintattack', 'fireblast', 'firepunch', 'firespin',
    'fissure', 'flail', 'flamethrower', 'flamewheel', 'flash', 'flatter',
    'fly', 'focusenergy', 'focuspunch', 'followme', 'foresight', 'frenzyplant',
    'frustration', 'furyattack', 'furycutter', 'furyswipes', 'futuresight', 'gigadrain',
    'glare', 'grasswhistle', 'growl', 'growth', 'grudge', 'guillotine',
    'gust', 'hail', 'harden', 'haze', 'headbutt', 'healbell',
    'heatwave', 'helpinghand', 'hiddenpower', 'highjumpkick', 'hornattack', 'horndrill',
    'howl', 'hydrocannon', 'hydropump', 'hyperbeam', 'hyperfang', 'hypervoice',
    'hypnosis', 'iceball', 'icebeam', 'icepunch', 'iciclespear', 'icywind',
    'imprison', 'ingrain', 'irondefense', 'irontail', 'jumpkick', 'karatechop',
    'kinesis', 'knockoff', 'leafblade', 'leechlife', 'leechseed', 'leer',
    'lick', 'lightscreen', 'lockon', 'lovelykiss', 'lowkick', 'lusterpurge',
    'machpunch', 'magicalleaf', 'magiccoat', 'magnitude', 'meanlook', 'meditate',
    'megadrain', 'megahorn', 'megakick', 'megapunch', 'memento', 'metalclaw',
    'metalsound', 'meteormash', 'metronome', 'milkdrink', 'mimic', 'mindreader',
    'minimize', 'mirrorcoat', 'mirrormove', 'mist', 'mistball', 'moonlight',
    'morningsun', 'muddywater', 'mudshot', 'mudslap', 'mudsport', 'naturepower',
    'needlearm', 'nightmare', 'nightshade', 'octazooka', 'odorsleuth', 'outrage',
    'overheat', 'painsplit', 'paleowave', 'payday', 'peck', 'perishsong',
    'petaldance', 'pinmissile', 'poisonfang', 'poisongas', 'poisonpowder', 'poisonsting',
    'poisontail', 'polarflare', 'pound', 'powdersnow', 'present', 'protect',
    'psybeam', 'psychic', 'psychoboost', 'psychup', 'psywave', 'pursuit',
    'quickattack', 'rage', 'raindance', 'rapidspin', 'razorleaf', 'razorwind',
    'recover', 'recycle', 'reflect', 'refresh', 'rest', 'return',
    'revenge', 'reversal', 'roar', 'rockblast', 'rockslide', 'rocksmash',
    'rockthrow', 'rocktomb', 'roleplay', 'rollingkick', 'rollout', 'sacredfire',
    'safeguard', 'sandattack', 'sandstorm', 'sandtomb', 'scaryface', 'scratch',
    'screech', 'secretpower', 'seismictoss', 'selfdestruct', 'shadowball', 'shadowpunch',
    'shadowstrike', 'sharpen', 'sheercold', 'shockwave', 'signalbeam', 'silverwind',
    'sing', 'sketch', 'skillswap', 'skullbash', 'skyattack', 'skyuppercut',
    'slackoff', 'slam', 'slash', 'sleeppowder', 'sleeptalk', 'sludge',
    'sludgebomb', 'smellingsalts', 'smog', 'smokescreen', 'snatch', 'snore',
    'softboiled', 'solarbeam', 'sonicboom', 'spark', 'spiderweb', 'spikecannon',
    'spikes', 'spite', 'spitup', 'splash', 'spore', 'steelwing',
    'stockpile', 'stomp', 'strength', 'stringshot', 'struggle', 'stunspore',
    'submission', 'substitute', 'sunnyday', 'superfang', 'superpower', 'supersonic',
    'surf', 'swagger', 'swallow', 'sweetkiss', 'sweetscent', 'swift',
    'swordsdance', 'synthesis', 'tackle', 'tailglow', 'tailwhip', 'takedown',
    'taunt', 'teeterdance', 'teleport', 'thief', 'thrash', 'thunder',
    'thunderbolt', 'thunderpunch', 'thundershock', 'thunderwave', 'tickle', 'torment',
    'toxic', 'transform', 'triattack', 'trick', 'triplekick', 'twineedle',
    'twister', 'uproar', 'vinewhip', 'visegrip', 'vitalthrow', 'volttackle',
    'waterfall', 'watergun', 'waterpulse', 'watersport', 'waterspout', 'weatherball',
    'whirlpool', 'whirlwind', 'willowisp', 'wingattack', 'wish', 'withdraw',
    'wrap', 'yawn', 'zapcannon',
})

# Exact Gen 3 moves counted under counter.get('Physical') by queryMoves (pin 24c80eef):
# category == 'Physical' and neither move.damage nor move.damageCallback.
PHYSICAL_COUNTER_MOVES: frozenset[str] = frozenset({
    'acid', 'aerialace', 'aeroblast', 'aircutter', 'ancientpower', 'armthrust',
    'astonish', 'barrage', 'bide', 'bind', 'bodyslam', 'boneclub',
    'bonemerang', 'bonerush', 'bounce', 'brickbreak', 'cometpunch', 'constrict',
    'covet', 'crosschop', 'crushclaw', 'cut', 'dig', 'dizzypunch',
    'doomdesire', 'doubleedge', 'doublekick', 'doubleslap', 'drillpeck', 'dynamicpunch',
    'earthquake', 'eggbomb', 'explosion', 'extremespeed', 'facade', 'fakeout',
    'falseswipe', 'fissure', 'flail', 'fly', 'focuspunch', 'frustration',
    'furyattack', 'furycutter', 'furyswipes', 'guillotine', 'gust', 'headbutt',
    'highjumpkick', 'hornattack', 'horndrill', 'hyperbeam', 'hyperfang', 'hypervoice',
    'irontail', 'jumpkick', 'karatechop', 'leechlife', 'lick', 'lowkick',
    'machpunch', 'magnitude', 'megahorn', 'megakick', 'megapunch', 'metalclaw',
    'meteormash', 'mudshot', 'mudslap', 'paleowave', 'payday', 'peck',
    'pinmissile', 'poisonfang', 'poisonsting', 'poisontail', 'pound', 'present',
    'quickattack', 'rage', 'rapidspin', 'razorwind', 'return', 'revenge',
    'reversal', 'rockblast', 'rockslide', 'rocksmash', 'rockthrow', 'rocktomb',
    'rollingkick', 'rollout', 'sandtomb', 'scratch', 'secretpower', 'selfdestruct',
    'shadowball', 'shadowpunch', 'shadowstrike', 'signalbeam', 'silverwind', 'skullbash',
    'skyattack', 'skyuppercut', 'slam', 'slash', 'sludge', 'sludgebomb',
    'smellingsalts', 'smog', 'snore', 'spikecannon', 'spitup', 'steelwing',
    'stomp', 'strength', 'struggle', 'submission', 'superpower', 'swift',
    'tackle', 'takedown', 'thrash', 'triattack', 'triplekick', 'twineedle',
    'uproar', 'visegrip', 'vitalthrow', 'weatherball', 'wingattack', 'wrap',
})


def _id(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def _canonical_species_id(value: Any) -> str:
    sid = _id(value)
    if sid.startswith("unown") and sid != "unown":
        return "unown"
    return sid


def _row_field(census_row: Any, name: str, default: Any = None) -> Any:
    if isinstance(census_row, Mapping):
        return census_row.get(name, default)
    return getattr(census_row, name, default)


def _calc_hp(base_hp: int, iv_hp: int, ev_hp: int, level: int) -> int:
    """Gen 3 HP formula used by data/random-battles/gen3/teams.ts:575,598,606."""
    return ((2 * base_hp + iv_hp + (ev_hp // 4) + 100) * level) // 100 + 10


def _move_is_physical(move_id: str) -> bool:
    if move_id.startswith("hiddenpower") and len(move_id) > len("hiddenpower"):
        hp_type = move_id[len("hiddenpower"):]
        if hp_type not in HIDDEN_POWER_IVS:
            raise ValueError(f"unknown Gen 3 Hidden Power type in move {move_id!r}")
        return hp_type in PHYSICAL_TYPES
    if move_id not in KNOWN_MOVES:
        raise ValueError(f"unknown Gen 3 move {move_id!r}")
    return move_id in PHYSICAL_COUNTER_MOVES


def expected_evs_ivs(
    species: str,
    level: int,
    moves: Sequence[str],
    item: str = "",
) -> tuple[dict[str, int], dict[str, int]]:
    """Exact (evs, ivs) produced by data/random-battles/gen3/teams.ts:534-608 for one set."""
    species_id = _canonical_species_id(species)
    if species_id not in SPECIES_INFO:
        raise ValueError(f"unknown Gen 3 species {species!r}")
    if type(level) is not int or not (1 <= level <= 100):
        raise ValueError(f"invalid level {level!r}")
    base_hp, _ = SPECIES_INFO[species_id]
    norm_moves = [_id(m) for m in moves if m]
    item_id = _id(item)

    evs = {s: 85 for s in STATS}
    ivs = {s: 31 for s in STATS}

    physical_count = 0
    hp_type: str | None = None
    for m in norm_moves:
        if _move_is_physical(m):
            physical_count += 1
        if m.startswith("hiddenpower") and len(m) > len("hiddenpower"):
            hp_type = m[len("hiddenpower"):]

    has_hidden_power = hp_type is not None
    if has_hidden_power:
        for stat, val in HIDDEN_POWER_IVS[hp_type].items():
            ivs[stat] = val

    move_set = set(norm_moves)

    # First optimal-HP loop (data/random-battles/gen3/teams.ts:574-589).
    while evs["hp"] > 1:
        hp = _calc_hp(base_hp, ivs["hp"], evs["hp"], level)
        if "substitute" in move_set and ("flail" in move_set or "reversal" in move_set):
            if hp % 4 > 0:
                break
        elif "substitute" in move_set and item_id in PINCH_BERRIES:
            if hp % 4 == 0:
                break
        elif "bellydrum" in move_set:
            if hp % 2 > 0:
                break
        else:
            break
        evs["hp"] -= 4

    # Minimize confusion damage (data/random-battles/gen3/teams.ts:592-595).
    if physical_count == 0 and "transform" not in move_set:
        evs["atk"] = 0
        ivs["atk"] = (ivs["atk"] or 31) - 28 if has_hidden_power else 0

    # Second optimal-HP block (data/random-battles/gen3/teams.ts:598-608).
    hp = _calc_hp(base_hp, ivs["hp"], evs["hp"], level)
    if "substitute" in move_set and any(m in move_set for m in ("endeavor", "flail", "reversal")):
        if hp % 4 == 0:
            evs["hp"] -= 4
    elif "substitute" in move_set and item_id in PINCH_BERRIES:
        while hp % 4 > 0:
            evs["hp"] -= 4
            hp = _calc_hp(base_hp, ivs["hp"], evs["hp"], level)

    return evs, ivs


def allowed_genders(species: str) -> tuple[str | None, frozenset[str]]:
    """Return (fixed_gender_or_None, allowed_explicit_genders) under pokezero.gen3-gender-policy.v1."""
    species_id = _canonical_species_id(species)
    if species_id not in SPECIES_INFO:
        raise ValueError(f"unknown Gen 3 species {species!r}")
    _, fixed = SPECIES_INFO[species_id]
    if fixed:
        return fixed, frozenset({fixed})
    return None, frozenset({"M", "F"})


def _check_stat_table(
    actual: Any,
    expected: Mapping[str, int],
    code: str,
    field: str,
) -> list[tuple[str, str, str]]:
    if not isinstance(actual, Mapping):
        return [(code, field, f"{field} must be a mapping with keys {STATS}, got {type(actual).__name__}")]
    keys = set(actual.keys())
    if keys != STAT_KEYS:
        missing = sorted(STAT_KEYS - keys)
        extra = sorted(keys - STAT_KEYS)
        return [(code, field, f"{field} keys mismatch: missing={missing} extra={extra}")]
    diffs = []
    for stat in STATS:
        val = actual[stat]
        exp = expected[stat]
        if type(val) is not int or val != exp:
            diffs.append(f"{stat}={val!r} (expected {exp})")
    if diffs:
        return [(code, field, f"{field} mismatch: " + ", ".join(diffs))]
    return []


def check_set(authored_set: Mapping[str, Any], census_row: Any) -> list[tuple[str, str, str]]:
    """Check nature, EVs, IVs and gender of ``authored_set`` against ``census_row``.

    Returns a list of ``(code, field, detail)`` findings with codes in
    ``{LEGAL_NATURE, LEGAL_EVS, LEGAL_IVS, LEGAL_GENDER}``. Empty list means all four fields
    comply with the pinned December Gen 3 Random Battle generator (commit 24c80eef) and
    registered gender policy.
    """
    species = _row_field(census_row, "species")
    level = _row_field(census_row, "level")
    if type(level) is not int:
        raise ValueError(f"census_row level must be an int, got {level!r}")
    moves = _row_field(census_row, "moves")
    item = _row_field(census_row, "item", "")
    exp_evs, exp_ivs = expected_evs_ivs(species, level, moves, item)
    fixed_gender, allowed_explicit = allowed_genders(species)

    findings: list[tuple[str, str, str]] = []

    # 1. Nature: generator sets no nature (teams.ts:614-627); field must be absent, None, or "".
    if "nature" in authored_set:
        nature = authored_set["nature"]
        if nature is not None and nature != "":
            findings.append((
                LEGAL_NATURE,
                "nature",
                f"gen3 randomSet sets no nature (must be absent or empty), got {nature!r}",
            ))

    # 2. EVs (teams.ts:534,574-608).
    findings.extend(_check_stat_table(authored_set.get("evs"), exp_evs, LEGAL_EVS, "evs"))

    # 3. IVs (teams.ts:535,555-571,592-595).
    findings.extend(_check_stat_table(authored_set.get("ivs"), exp_ivs, LEGAL_IVS, "ivs"))

    # 4. Gender (teams.ts:618 + registered gender policy pokezero.gen3-gender-policy.v1).
    if "gender" in authored_set:
        gender = authored_set["gender"]
        if gender is not None and gender != "":
            if type(gender) is not str or gender not in allowed_explicit:
                rule = f"fixed {fixed_gender!r}" if fixed_gender else f"mixed {sorted(allowed_explicit)}"
                findings.append((
                    LEGAL_GENDER,
                    "gender",
                    f"species {_canonical_species_id(species)} allows {rule} (or absent/empty), got {gender!r}",
                ))

    return findings
