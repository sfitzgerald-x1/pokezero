"""Pure source maintenance checks; no runtime, device or gameplay imports."""
import ast,hashlib,json,subprocess,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE='4557de220d2fe51d0b5408577ac350a5bfd89fa9'
REPAIR='77288c9d88030754cdc1164a4f29ffeb69473d3d'
def constant(file,key):
 tree=ast.parse((ROOT/'gpu_engine'/file).read_text())
 return ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id==key for t in n.targets)))
CERTIFIED_FILES=('chance_consumers.py','chance_consumers_pins.py','ordinary_law.py','conditional_law.py',
                 'engine_source_frame_witness.py','phase_d_chance.py')
PIN_CONSTANTS={'SOURCE_PINS','MAPPING_PINS','DOMAIN_PINS','KERNEL_PINS','DOMAIN_SHA256','KERNEL_SHA256'}
def certified_digests(file):
 """(body sha256, mapping-keys sha256) of gpu_engine/`file`: the body is the UTF-8 source text with every line of a
 top-level pin-constant assignment removed; the mappings are the JSON of each pin table's keys, in file order."""
 path=ROOT/'gpu_engine'/file
 if not path.is_file():raise AssertionError(f'missing certified source file: {path}')
 text=path.read_text()
 lines=text.splitlines(keepends=True)
 current=ast.parse(text)
 skip=set()
 mappings={}
 for node in current.body:
  if isinstance(node,ast.Assign):
   for target in node.targets:
    if isinstance(target,ast.Name):
     if target.id in PIN_CONSTANTS:
      skip.update(range(node.lineno,node.end_lineno+1))
     if target.id in ('SOURCE_PINS','MAPPING_PINS','DOMAIN_PINS','KERNEL_PINS'):
      mappings[target.id]=list(ast.literal_eval(node.value))
 body_text=''.join(line for idx,line in enumerate(lines,1) if idx not in skip)
 return (hashlib.sha256(body_text.encode()).hexdigest(),
         hashlib.sha256(json.dumps(mappings,sort_keys=True,separators=(',',':')).encode()).hexdigest())
# The certification in force before the wave-1 integration (the last one the comment in the test below describes,
# extended by the Gen 3 enrolments). Kept verbatim: each value is either still asserted as current (it is unchanged by
# wave 1) or asserted SUPERSEDED (the wave-1 bytes really differ from it) and replaced in WAVE1_CERTIFIED by name.
PRE_WAVE1_CERTIFIED={
 'chance_consumers.py':('15021fb148d2a52a77ed4f4d98f12f1e4ea2926841c2d045ed0e203a96a817dc','44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a'),
 'chance_consumers_pins.py':('73a50c7e1460c113d8e301fc9eb37c303b13aace52ec5d170907385cadccba69','599a80f2ad9b394df38aad2121d6ee48f761412119e0523777a835949a1be7b9'),
 'phase_d_chance.py':('c7e35b5286d7caba2aae21fdab95ce4dd02e0a2dfb08d35f32515dadbe24f00d','599a80f2ad9b394df38aad2121d6ee48f761412119e0523777a835949a1be7b9'),
 'conditional_law.py':('2058172422a814d27726d356cbdf481f033c09f0da865886cf7453ee78ab4b76','9991db50f025f662b47e60baf128794e8b02e1c9ef22d3915dc6d0b3181dd561'),
 'engine_source_frame_witness.py':('70c3126ea94b45ba5b6d21f94fc8856e4455011333d78c10e0ecfd1c818a9be1','903730bb83aba800020917a624d34f6ebcf62405d9040f6747b16fe333230c53'),
 'ordinary_law.py':('a6e9ed31d7b96d7b608c7bcabd5e7897a99176f9af9b862e9a7cb92ad1442a71','91f9b82c08e15a2cdc7c08d46d9dbee5280cd118e67b0da83f0e3293f5f373cf'),
}
# Wave-1 integration (W13 + W15, the residual_ties binding and the residual_volatiles enrolment): the bodies of
# chance_consumers.py, phase_d_chance.py, conditional_law.py and ordinary_law.py changed (residual_ties planners, saved
# bank and refusals; DOMAIN_MODULES / KERNEL_MODULES gained residual_volatiles; corrected citations), and the pin-key
# inventories of chance_consumers_pins.py, phase_d_chance.py (SOURCE_PINS, DOMAIN_PINS), conditional_law.py
# (KERNEL_PINS), ordinary_law.py (DOMAIN_PINS) and engine_source_frame_witness.py (SOURCE_PINS) gained
# residual_volatiles.py. The body of engine_source_frame_witness.py also changed in wave 1: its Encore cutpoint
# count is 2 + residual_order.EVENTS (one per residual event plus the two move-loop visits) instead of the literal 16,
# so its body is a declared replacement too. Unchanged: chance_consumers.py's mappings (it holds no pin table) and
# chance_consumers_pins.py's body (its docstring). All twelve values below are the reviewer-accepted wave-1
# certification (round-2 verdict, section 2), installed by name; the two unchanged components equal their
# PRE_WAVE1_CERTIFIED values. REFERENCE_NEEDED is kept for the failure message of a future replacement.
REFERENCE_NEEDED='REFERENCE NEEDED'
PRINT_CERTIFIED='python -B tests/test_gpu_engine_double_edge_source_bindings.py --print-certified'
WAVE1_CERTIFIED={
 'chance_consumers.py':('d3ccc144347781add7cc97b5fda527db12ffa9f40a5d1e047b6758ce7d7301a6','44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a'),
 'chance_consumers_pins.py':('73a50c7e1460c113d8e301fc9eb37c303b13aace52ec5d170907385cadccba69','5d1cd9f269e3e91cc64e4d7eb2b35c0214f27883865c315520d64b69c877661b'),
 'phase_d_chance.py':('cb022d3b9df260233e7d548d5dfaaaa339d78f37b36daa4956fc80c095941aab','5d1cd9f269e3e91cc64e4d7eb2b35c0214f27883865c315520d64b69c877661b'),
 'conditional_law.py':('d7ec580e5ece2e260c2edfac12412cffd9d03fcbee6d2d6db44a30db1ad6dce6','f879f8abcf6e64c0a6004a7ba155719e7786717978b486bf42ad9d36d69dbaad'),
 'engine_source_frame_witness.py':('6eabfc8cf8e6ae8b512e7aaf669984310f1e1c781bc48926b87c482dcd2cb5ff','8b87c28bd81915c9e011224952ec49629c2c8199c21692bfa378d9d8a51d3068'),
 'ordinary_law.py':('c755dfc9691d8a7821b9a569c88f06800fe8b9f6876dc8ebf870365acf8a9af8','4e1f4722faffb49cc0809937149133ef832affbe0c8533cd7d1d071d84e289f5'),
}
# The declared wave-1 replacements, by (file, part): exactly these may differ from PRE_WAVE1_CERTIFIED.
WAVE1_REPLACED=frozenset({('chance_consumers.py','body'),('chance_consumers_pins.py','mappings'),
 ('phase_d_chance.py','body'),('phase_d_chance.py','mappings'),('conditional_law.py','body'),
 ('conditional_law.py','mappings'),('engine_source_frame_witness.py','body'),('engine_source_frame_witness.py','mappings'),
 ('ordinary_law.py','body'),('ordinary_law.py','mappings')})
# Wave-2 integration (W05 multi-hit on K a99c37495e, structural merge b62fafc0af, and its source enrolment at the wave-2
# pin step). Each component is declared by what wave 2 really changes in that file,
# not both components for every file. "body" is the file with every top-level pin-constant assignment removed, so a
# module-list edit (DOMAIN_MODULES / KERNEL_MODULES are not pin constants) and any W05 code change are body changes;
# "mappings" is the key inventory of the pin tables, so an enrolment that adds a pinned file is a mappings change and a
# refreshed pin value is neither.
#  - chance_consumers.py: BODY replaced (the W05 planner declarations: MULTIHIT_* constants, the multihit.* CONSUMERS
#    entries and the held_extra import; DOMAIN_MODULES gains held_extra, markers, multihit). Mappings kept: it holds no
#    pin table (its pins live in chance_consumers_pins.py), so its mappings are the empty-JSON digest of wave 1.
#  - chance_consumers_pins.py: MAPPINGS replaced (SOURCE_PINS gains held_extra.py, 16 -> 17; DOMAIN_PINS gains the three,
#    35 -> 38). Body kept: the file is its docstring plus the two pin tables, and neither W05 nor the enrolment edits
#    the docstring.
#  - phase_d_chance.py: BODY replaced (the mirrored W05 planner declarations and held_extra import; DOMAIN_MODULES gains
#    the three) and MAPPINGS replaced (SOURCE_PINS gains held_extra.py; DOMAIN_PINS gains the three).
#  - conditional_law.py: BODY replaced (W05's saved multihit copy in the suspended key and the
#    SAVED_MULTIHIT_QUEUED_MEMBER refusal; KERNEL_MODULES gains the three) and MAPPINGS replaced (KERNEL_PINS gains the
#    three; MAPPING_PINS keeps its four keys).
#  - engine_source_frame_witness.py: MAPPINGS replaced (SOURCE_PINS gains held_extra.py, markers.py, multihit.py,
#    98 -> 101). Body kept: no W05 change to its code is declared, and the enrolment adds pin keys only.
#  - ordinary_law.py: BODY replaced (W05's separate MULTIHIT_BANK, the symbolic / concrete multihit carry and the
#    ORDINARY_NATIVE_MULTIHIT_CONSUMER refusals) and MAPPINGS replaced (DOMAIN_PINS gains the three; MAPPING_PINS keeps
#    its six keys).
# A component declared kept must equal its WAVE1_CERTIFIED value; one declared replaced must really differ from it on the
# live bytes (checked before its new value is looked at, so a wrong declaration fails by name even while the value is
# uninstalled). Every replaced value is REFERENCE_NEEDED until it is measured with PRINT_CERTIFIED in the candidate tree
# AFTER scripts/refresh_source_pins.py has reached its fixed point, and accepted by the reviewer by name (SHOW FIRST).
WAVE2_CERTIFIED={
 'chance_consumers.py':('c09f755925c504df2496a25923497cfded9ab5aa59e608a64384668b816179f3','44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a'),
 'chance_consumers_pins.py':('73a50c7e1460c113d8e301fc9eb37c303b13aace52ec5d170907385cadccba69','872bb9a9e583ce5ccd6c9a3b8470d3b3884b688aa989448c4eea91d4f441cdad'),
 'phase_d_chance.py':('f9595c88b9a8ff8237aa2fe92cc9f4321f4d1b236adda1caf6aade790eebce63','872bb9a9e583ce5ccd6c9a3b8470d3b3884b688aa989448c4eea91d4f441cdad'),
 'conditional_law.py':('29a332b0466a2264bda14ea072056ff16f6ccabb6c9d4a69cf8a5a3f53e71f85','6c01e04a4df9164c896f41200f20a6b93adf67ccf4bcab51399e31db9c14485d'),
 'engine_source_frame_witness.py':('6eabfc8cf8e6ae8b512e7aaf669984310f1e1c781bc48926b87c482dcd2cb5ff','2a81ab8c55d4941c199f7de59286a1819b2937732d5ca633110e02fa2281c9a6'),
 'ordinary_law.py':('0abb0631b3aba056342e1c3b313d19f0b2dc9d9471b2e66518f55671fbe3f1b2','760a2f5a8aac1cf8fc17dddb6b35612607d0ae16909b6b4767a4405b73dd4eb7'),
}
# The declared wave-2 replacements, by (file, part): exactly these may differ from WAVE1_CERTIFIED.
WAVE2_REPLACED=frozenset({('chance_consumers.py','body'),('chance_consumers_pins.py','mappings'),
 ('phase_d_chance.py','body'),('phase_d_chance.py','mappings'),('conditional_law.py','body'),
 ('conditional_law.py','mappings'),('engine_source_frame_witness.py','mappings'),
 ('ordinary_law.py','body'),('ordinary_law.py','mappings')})
# Wave-3 integration (W08 delayed attacks and W12 variable moves on main a2c4f4331).
WAVE3_REPLACED=WAVE2_REPLACED
WAVE3_CERTIFIED={
 'chance_consumers.py':('87580e43f1f5a24ebcb1d07e40e2c73c2e6dc43bce5c0018099ab4b5e1aa05f5',
                        '44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a'),
 'chance_consumers_pins.py':('73a50c7e1460c113d8e301fc9eb37c303b13aace52ec5d170907385cadccba69',
                             'f3c02f51097d90d6923e6fad0bb0bcaeed569e87b4c4bfb558c1599f5d9625f5'),
 'ordinary_law.py':('8b1e4f45a1d9accf5a207aaf927d1aa867d49713cf82a626d4037bdfd1764ed0',
                    '815813fea2c948aa3987c229ed2585a4125618796174765915e55657ecc8df56'),
 'conditional_law.py':('4124402b6d50b3e65f28a2c83d9f1615aa67da71b29de3ee9d36aac899b59c80',
                       '25b4c160a355facef539c30ce1c9f7a3860d932a137a26926d0210fde776e81b'),
 'engine_source_frame_witness.py':('6eabfc8cf8e6ae8b512e7aaf669984310f1e1c781bc48926b87c482dcd2cb5ff',
                                   'bbccbfe7572ec507a733d519fffcf4e77958ba13d090c104a51709dac25343e1'),
 'phase_d_chance.py':('5482ffe8eeb057a1fb47cbf8be883f8a464e2b85361a214d220f2fd6c8b72a9c',
                      'f3c02f51097d90d6923e6fad0bb0bcaeed569e87b4c4bfb558c1599f5d9625f5'),
}
# Wave-4 integration (W09 berries, W14 power_markers, W16 stockpile, and stockpile.py source enrolment) stacked on Wave 3:
#  - chance_consumers.py: BODY replaced (DOMAIN_MODULES gains stockpile; W16's _stockpile_damage crit / damage-roll
#    declaration). Mappings kept (no pin table).
#  - chance_consumers_pins.py: MAPPINGS replaced (DOMAIN_PINS gains stockpile, 42 -> 43; refreshed SOURCE_PINS). Body kept.
#  - phase_d_chance.py: BODY replaced (mirrored _stockpile_damage; DOMAIN_MODULES gains stockpile) and MAPPINGS replaced.
#  - conditional_law.py: BODY replaced (KERNEL_MODULES gains stockpile) and MAPPINGS replaced.
#  - engine_source_frame_witness.py: MAPPINGS replaced (SOURCE_PINS gains stockpile, 105 -> 106). Body kept.
#  - ordinary_law.py: MAPPINGS replaced (DOMAIN_PINS gains stockpile; refreshed MAPPING_PINS). Body kept.
WAVE4_CERTIFIED={
 'chance_consumers.py':('00b6b20b7064ff54b7dd86082de7a82433db768229803659675b44da793b1743',
                        WAVE3_CERTIFIED['chance_consumers.py'][1]),
 'chance_consumers_pins.py':(WAVE3_CERTIFIED['chance_consumers_pins.py'][0],
                             '73d61e3a3e71f75bfb0d85f670abffeba6870b3f1e7d61e86b4d89dd94be8695'),
 'phase_d_chance.py':('f893d82e945302a35202e6c8330b90e81cddef6a5b3800fec77d631fcce1cacc',
                      '73d61e3a3e71f75bfb0d85f670abffeba6870b3f1e7d61e86b4d89dd94be8695'),
 'conditional_law.py':('189740fa343cfa7ad304eeb8933385d32b9e037b2facd525b5656c897d9d09c6',
                       '3b09fcfdb32d179bff48855f0fe1731578d1e80f3ee0471eab32eb41b4960c3a'),
 'engine_source_frame_witness.py':(WAVE3_CERTIFIED['engine_source_frame_witness.py'][0],
                                   '0f2b6f8372cef361bd6994f932db97bd2ebc8aaf7862f542a2d775974242fc51'),
 'ordinary_law.py':(WAVE3_CERTIFIED['ordinary_law.py'][0],
                    'e60201d94c7149fd54ba07ea7863e936e9fa7a1c94d7768eef6c89543bd73b6a'),
}
# The declared wave-4 replacements, by (file, part): exactly these may differ from WAVE3_CERTIFIED.
WAVE4_REPLACED=frozenset({('chance_consumers.py','body'),('chance_consumers_pins.py','mappings'),
 ('phase_d_chance.py','body'),('phase_d_chance.py','mappings'),('conditional_law.py','body'),
 ('conditional_law.py','mappings'),('engine_source_frame_witness.py','mappings'),('ordinary_law.py','mappings')})
# Wave-5 integration (W06 locked moves on main 3de31269dc, and its enrolment of locked_moves.py).
WAVE5_REPLACED=WAVE2_REPLACED
WAVE5_CERTIFIED={
 'chance_consumers.py':('e0c0279b38db203e2add3bfb577e6f529a11b11cd7789a5cfc3652be077c9ebd',
                        WAVE4_CERTIFIED['chance_consumers.py'][1]),
 'chance_consumers_pins.py':(WAVE4_CERTIFIED['chance_consumers_pins.py'][0],
                             'c3b63dcd5cd39ddc97007748700148fad4413803a95469a8af319f315fb6c886'),
 'phase_d_chance.py':('a3032eb903295d2d94c20dec3384eaa6c58f1bf2979d16277ed369d58622a37c',
                      'c3b63dcd5cd39ddc97007748700148fad4413803a95469a8af319f315fb6c886'),
 'conditional_law.py':('805557463829e6f19d97ce7eb194534dfac3c810b710eb022dd288140e2f8cea',
                       'd87a2a3401826c6dafd6aa290397a5fcdd24bb3c4eff73d3fe28ac357fa04013'),
 'engine_source_frame_witness.py':(WAVE4_CERTIFIED['engine_source_frame_witness.py'][0],
                                   '2a63b0ee1b9fe4598a9271086fe2cc5a997c9196527b01b5fabf1113a6b29545'),
 'ordinary_law.py':('1cf5c3d4ba7ad153793e48928a9652acff33e73409b327b85354ab7549b114ba',
                    '4d44358415e1f80ca4f5dfa30562e2ff944832739ff1a982556a5cacf0c13e5b'),
}
# Wave-6 integration (W07, W19, W23 over Wave 5). Declared by what wave 6 really changes in each file:
#  - chance_consumers.py: BODY replaced (item_pick.* CONSUMERS, frozen-tail guard, item_pick observation; DOMAIN_MODULES
#    gains two_turn, 44 -> 45). Mappings kept (no pin table there).
#  - chance_consumers_pins.py: MAPPINGS replaced (DOMAIN_PINS gains two_turn.py, 44 -> 45; SOURCE_PINS keeps 17 keys). Body kept.
#  - phase_d_chance.py: BODY replaced (mirrored planner declarations and module list) and MAPPINGS replaced (DOMAIN_PINS +two_turn.py).
#  - conditional_law.py: BODY replaced (saved item_pick copy in suspended key, SAVED_ITEM_PICK_NATIVE_UNSUPPORTED; KERNEL_MODULES +two_turn) and MAPPINGS replaced.
#  - engine_source_frame_witness.py: MAPPINGS replaced (SOURCE_PINS gains two_turn.py, 107 -> 108). Body kept.
#  - ordinary_law.py: BODY replaced (ITEM_PICK_BANK, item_pick carry, ORDINARY_NATIVE_ITEM_PICK_CONSUMER) and MAPPINGS replaced.
WAVE6_REPLACED=WAVE2_REPLACED
WAVE6_CERTIFIED={
 'chance_consumers.py':('ff58836f00cb07e4833e71d059f34b0b82e57ae593f7136f8eb681b9761026c8',
                        WAVE5_CERTIFIED['chance_consumers.py'][1]),
 'chance_consumers_pins.py':(WAVE5_CERTIFIED['chance_consumers_pins.py'][0],
                             '37c6e0f5217e5aca6c11ae060f910279cdaaf30804f6ac57a5f55fa4c11ef169'),
 'phase_d_chance.py':('a79b59163cc1b011be214e53d80fe33f5d26948aa1ec1329b30ae39dd93bdb79',
                      '37c6e0f5217e5aca6c11ae060f910279cdaaf30804f6ac57a5f55fa4c11ef169'),
 'conditional_law.py':('3f85b80b0509de71ff8555ff416c08a519bc6ff297188fb1ee1d57c8022c0c34',
                       '46855191660300865c1efc832f2ec430c93b7a246c2994a26bdc8f17a855ab93'),
 'engine_source_frame_witness.py':(WAVE5_CERTIFIED['engine_source_frame_witness.py'][0],
                                   'd01f927e46f0f79534666ddfe79745a49292d4a265397cda46fe1eb91a48e0f2'),
 'ordinary_law.py':('ad0cccf27a2e6a593fc2877a89d3aa781051c7141b62544efc3c07496aec7418',
                    '94f9870eff37403b9a472d2f3eb716c8e3a9e3277c9958d39326cec53a0f9609'),
}
# Wave-7 integration (W10 restrictions, W11 markers readers) and restrictions.py's enrolment (domain 45 -> 46, frame
# witness 108 -> 109), declared per component over Wave 6:
#  - chance_consumers.py, phase_d_chance.py, conditional_law.py: BODY replaced (the W10 / W11 planner declarations, the
#    SAVED_RESTRICTION / SAVED_MARKER refusals, the module lists).
#  - chance_consumers_pins.py, phase_d_chance.py, ordinary_law.py (DOMAIN_PINS), conditional_law.py (KERNEL_PINS) and
#    engine_source_frame_witness.py (SOURCE_PINS): MAPPINGS replaced, restrictions.py added.
#  - Kept: chance_consumers.py's mappings (no pin table), and the bodies of chance_consumers_pins.py,
#    engine_source_frame_witness.py and ordinary_law.py (pin keys only).
WAVE7_CERTIFIED={
 'chance_consumers.py':('af6a882767232fee2c02c016de5fabdac41cdb042c1805fcc3bfe4741befd5d1',
                        WAVE6_CERTIFIED['chance_consumers.py'][1]),
 'chance_consumers_pins.py':(WAVE6_CERTIFIED['chance_consumers_pins.py'][0],
                             'c25ecce7a518fb7ebc025ba5d18186a230b9b2ce7f58eba6e1bce90769a7ffb1'),
 'phase_d_chance.py':('4f4c411d25e5da560e977e1808fbe98bedabcca35f16351359e0071deac5b639',
                      'c25ecce7a518fb7ebc025ba5d18186a230b9b2ce7f58eba6e1bce90769a7ffb1'),
 'conditional_law.py':('391b437d3611f4dd84225b45f4c0b81536be110e545a7553de76c41df852cb4a',
                       '5f1cf7f34791847dd8252df8361e92f9b8500ed759f9c250b5e3358978112635'),
 'engine_source_frame_witness.py':(WAVE6_CERTIFIED['engine_source_frame_witness.py'][0],
                                   '128238715167083307d7f3451e79ef6bc2b131818b66f29b6c5361c467c3af6a'),
 'ordinary_law.py':(WAVE6_CERTIFIED['ordinary_law.py'][0],
                    '9fcd3618f291548b3c45b7a3923ca34933a8342c748445c456d35fbefa0bc5f4'),
}
# The declared wave-7 replacements, by (file, part): exactly these may differ from WAVE6_CERTIFIED.
WAVE7_REPLACED=frozenset({('chance_consumers.py','body'),('chance_consumers_pins.py','mappings'),
 ('phase_d_chance.py','body'),('phase_d_chance.py','mappings'),('conditional_law.py','body'),
 ('conditional_law.py','mappings'),('engine_source_frame_witness.py','mappings'),('ordinary_law.py','mappings')})
# W17 integration (M11d special damage + G1 party_order + W05 6th hit) and party_order.py / special_damage.py enrolment
# (domain 46 -> 48, frame witness 109 -> 111), declared per component over Wave 7:
#  - chance_consumers.py, phase_d_chance.py, ordinary_law.py, conditional_law.py: BODY replaced.
#  - chance_consumers_pins.py, phase_d_chance.py, ordinary_law.py, conditional_law.py, engine_source_frame_witness.py:
#    MAPPINGS replaced (party_order.py + special_damage.py added).
#  - Kept: chance_consumers.py's mappings, and the bodies of chance_consumers_pins.py and engine_source_frame_witness.py.
W17_CERTIFIED={
 'chance_consumers.py':('3ef6880c942abea3970d3e7822e89d5930cfdff25cf7a0d4fc33bb76ecc9db3a',
                        WAVE7_CERTIFIED['chance_consumers.py'][1]),
 'chance_consumers_pins.py':(WAVE7_CERTIFIED['chance_consumers_pins.py'][0],
                             'a87976a4215e6b1c261f82447a3122218d09ebdcb9143f0aa9c9e45c730b8905'),
 'phase_d_chance.py':('8e5d479322ec21c849feb4959ed5d9b0886ff4004101d8684a04b883ffaa4f65',
                      'a87976a4215e6b1c261f82447a3122218d09ebdcb9143f0aa9c9e45c730b8905'),
 'conditional_law.py':('8f9d29794741f18c77f2f1e26b859b2ae590319ec30969eff40427ec76afe099',
                       '1ff29fca2270e5540fcef5cbb4841095e4ea2222f906f2ee47900d7743e11fa6'),
 'engine_source_frame_witness.py':(WAVE7_CERTIFIED['engine_source_frame_witness.py'][0],
                                   '22636ea54cb9b18e602a7caff353f3e21d5a80fb29cfe6d75140c531766d5c21'),
 'ordinary_law.py':('a1c9f346a45a9f2ae36109f4d8a12b5a2a78f9352a7e05b22d9c058c0f574a7b',
                    'ee91890981ea97313535d35e1e2bf97b62385c153a301a3b9eb819c677d6e7b7'),
}
W17_REPLACED=frozenset({('chance_consumers.py','body'),('chance_consumers_pins.py','mappings'),
 ('phase_d_chance.py','body'),('phase_d_chance.py','mappings'),('conditional_law.py','body'),
 ('conditional_law.py','mappings'),('engine_source_frame_witness.py','mappings'),
 ('ordinary_law.py','body'),('ordinary_law.py','mappings')})
# W21 extends the two planners and both laws. All pin inventories stay at W17.
W21_CERTIFIED={
 **W17_CERTIFIED,
 'chance_consumers.py':('9209fcc5ccc330f0d3df7978a0dbcd49adb0d2de37dfebfa98174aa47d62fc31',
                        W17_CERTIFIED['chance_consumers.py'][1]),
 'ordinary_law.py':('3369a9583c070f3a2d6647b173ffaf2c9fe4f69e4ffa091657102550b61b1fcb',
                    W17_CERTIFIED['ordinary_law.py'][1]),
 'conditional_law.py':('0590c95eff3467359543c967132d12a796b57418ab587efecfa4bc4fe938c762',
                       W17_CERTIFIED['conditional_law.py'][1]),
 'phase_d_chance.py':('ccf0e91f01714a0338c5390136213bc3865d9adb50dc7acc8764678323fd520b',
                      W17_CERTIFIED['phase_d_chance.py'][1]),
}
W21_REPLACED=frozenset({
 ('chance_consumers.py','body'),('phase_d_chance.py','body'),
 ('ordinary_law.py','body'),('conditional_law.py','body')})

WAVE9_CERTIFIED={
 'chance_consumers.py':('c7805c71fb0cc41ec0977584f85207b1496e213a4dcf5b8291b1ba50b481c7ca',
                        W21_CERTIFIED['chance_consumers.py'][1]),
 'chance_consumers_pins.py':W21_CERTIFIED['chance_consumers_pins.py'],
 'phase_d_chance.py':('1e37922caaa9b98645e6197b5c26c1cc795b625c1071a1e445c148a769c37480',
                      W21_CERTIFIED['phase_d_chance.py'][1]),
 'conditional_law.py':('c34ddc34034fc2570f9aeefdc55719f253d6ace2e37ac3e0325ffbd6184002ee',
                       W21_CERTIFIED['conditional_law.py'][1]),
 'engine_source_frame_witness.py':W21_CERTIFIED['engine_source_frame_witness.py'],
 'ordinary_law.py':('44709cbc453a05ce5c857cb9934e76263688b961f8ea8b279eab42c258bb2bb2',
                    W21_CERTIFIED['ordinary_law.py'][1]),
}
WAVE9_REPLACED=frozenset({('chance_consumers.py','body'),('phase_d_chance.py','body'),('conditional_law.py','body'),
 ('ordinary_law.py','body')})
# Gen 3 wave 10 (W24 M10 Thief/Covet/Recycle/Mail + W20 Lansat/Starf unrefusal): item_transfer.py enrolled into
# DOMAIN_MODULES / KERNEL_MODULES (48 -> 49) and SOURCE_PINS (111 -> 112), _item_pick_seats extended for
# Thief/Covet/Recycle + _starf_pick_seats added in both planners, and _saved_item_pick_reachable updated for
# last_item + Starf in conditional_law.py.
WAVE10_CERTIFIED={
 'chance_consumers.py':('7215faa44e0af4404515d4955e8e2dc4d3e63014e19999c2f586ef21e42fdc7d',
                        WAVE9_CERTIFIED['chance_consumers.py'][1]),
 'chance_consumers_pins.py':(WAVE9_CERTIFIED['chance_consumers_pins.py'][0],
                             '8607760439ca7a02f82518e819724222974e2039587c4be8fc3724d84a1ad306'),
 'phase_d_chance.py':('e83b986aebc268d943b16bc92f3a0e38cd1340cf9fe8284bf3d7ae2ea00edfc9',
                      '8607760439ca7a02f82518e819724222974e2039587c4be8fc3724d84a1ad306'),
 'conditional_law.py':('7e44189b15f0c6ae46040dc6f1e4f477c742795433f7051146c8cfa105386b13',
                       'baaf5aedb36eec230d51271de0644d7894b70fbb09124e831a03073a5b54bd57'),
 'engine_source_frame_witness.py':(WAVE9_CERTIFIED['engine_source_frame_witness.py'][0],
                                   '19dd5b44fc5fc0531bfd861661b716c6cedfd478b83eac952286ed275554d41b'),
 'ordinary_law.py':(WAVE9_CERTIFIED['ordinary_law.py'][0],
                    'b5fbf96cec0f15f6f86ea2739ac2c44722da8796dc488556d23c27dcf948a185'),
}
WAVE10_REPLACED=frozenset({
 ('chance_consumers.py','body'),
 ('chance_consumers_pins.py','mappings'),
 ('phase_d_chance.py','body'),('phase_d_chance.py','mappings'),
 ('conditional_law.py','body'),('conditional_law.py','mappings'),
 ('engine_source_frame_witness.py','mappings'),
 ('ordinary_law.py','mappings'),
})
# Wave-11 integration (W26 M13: Camouflage/Conversion/Conversion 2/Mimic/Psych Up/Role Play/Sketch/Skill Swap +
# pp_ups + lastMoveUsed + conversion_type stream + copy_moves.py source enrolment) stacked on Wave 10:
#  - chance_consumers.py, phase_d_chance.py, conditional_law.py, ordinary_law.py: BODY replaced (conversion_type
#    declarations, saved copy, refusals, live line citations; DOMAIN_MODULES / KERNEL_MODULES gain copy_moves, 49 -> 50).
#  - chance_consumers_pins.py, phase_d_chance.py (DOMAIN_PINS), conditional_law.py (KERNEL_PINS), ordinary_law.py
#    (DOMAIN_PINS) and engine_source_frame_witness.py (SOURCE_PINS, 112 -> 113): MAPPINGS replaced (+copy_moves.py).
#  - Kept: chance_consumers.py's mappings, chance_consumers_pins.py's body, engine_source_frame_witness.py's body.
WAVE11_CERTIFIED={
 'chance_consumers.py':('49da29c3927861dd8125cbfb18cfec4fdcf12fb9e0c469346397ae7290b11e3f',
                        WAVE10_CERTIFIED['chance_consumers.py'][1]),
 'chance_consumers_pins.py':(WAVE10_CERTIFIED['chance_consumers_pins.py'][0],
                             'f2b8fbc90c00964d50c50d48b474b0f47dc43e57cfe22c38b8ab737d10b435a6'),
 'phase_d_chance.py':('a348607fe84941f18b59a215e29e6a6ae91e26f46ceab28cb1dc71c7f5c82cdf',
                      'f2b8fbc90c00964d50c50d48b474b0f47dc43e57cfe22c38b8ab737d10b435a6'),
 'conditional_law.py':('b13e05570bcf14bac3e4b33274c116290ddd3c66a9dfb3feaef635c0dd2fe6c0',
                       '2d5749adbf1d40cd31e8c0f07fb5da543809887bb885d0baf82a8b430c4d07b7'),
 'engine_source_frame_witness.py':(WAVE10_CERTIFIED['engine_source_frame_witness.py'][0],
                                   'ff3da241b527bdaadcfd226cf2ca0086a386408b8116237fe75482c03c8537cd'),
 'ordinary_law.py':('8240ae2132db24fb1534bc97ec50969e22ecda716cba840c329134d77933aaa2',
                    'b171d5420d3e55293ece345c398649a1c82318a7ae5aeaa03bc5233e45f97a72'),
}
WAVE11_REPLACED=WAVE2_REPLACED
# Wave-12 integration (W27 M15: Snatch, Magic Coat, G9 bounce_accuracy stream + reflect_steal.py source enrolment)
# stacked on Wave 11:
#  - chance_consumers.py, phase_d_chance.py, conditional_law.py, ordinary_law.py: BODY replaced (redirected-move closure,
#    bounce_accuracy declarations, saved copy, refusals, live line citations; DOMAIN_MODULES / KERNEL_MODULES gain
#    reflect_steal, 50 -> 51).
#  - chance_consumers_pins.py, phase_d_chance.py (DOMAIN_PINS), conditional_law.py (KERNEL_PINS), ordinary_law.py
#    (DOMAIN_PINS) and engine_source_frame_witness.py (SOURCE_PINS, 113 -> 114): MAPPINGS replaced (+reflect_steal.py).
#  - Kept: chance_consumers.py's mappings, chance_consumers_pins.py's body, engine_source_frame_witness.py's body.
WAVE12_CERTIFIED={
 'chance_consumers.py':('79d1c2445eda208a0571adc0d6e58242fea738ab27204b68bf11f88710a93288',
                        WAVE11_CERTIFIED['chance_consumers.py'][1]),
 'chance_consumers_pins.py':(WAVE11_CERTIFIED['chance_consumers_pins.py'][0],
                             '97fad2e5a4e7b56a19d13a2872148c5857bfd3cf3f0431b21c1472854f5208b2'),
 'phase_d_chance.py':('739c51593a0c00108ddff9d33e5be9d38b23cb7c39ce6ddb503d15b518539c16',
                      '97fad2e5a4e7b56a19d13a2872148c5857bfd3cf3f0431b21c1472854f5208b2'),
 'conditional_law.py':('05396b4bef7113b3df2c676eaa377636f058d83560df8065eda6342238f5f4e8',
                       '1a8b08168ad40b2276033ec90986a2c0c60b76723e726f7893963b159134aeff'),
 'engine_source_frame_witness.py':(WAVE11_CERTIFIED['engine_source_frame_witness.py'][0],
                                   '5284dd25bff6a2117a5a89a22e79042d4aba38f3a1bd622db5ee3a137f8399b1'),
 'ordinary_law.py':('7c693668e1e26b885fea8224592027404d3508eea7d4a1da398e941a026c9916',
                    'f08ddbf4bd37ada6f96931be450d289c0ac79f7b640f3354fa5217c9f24dae74'),
}
WAVE12_REPLACED=WAVE2_REPLACED
# Wave-13 integration (W25 M12: Metronome, Assist, Mirror Move, Nature Power + caller_pick / metronome streams +
# caller_wire.py / callers.py source enrolment) stacked on Wave 12:
#  - chance_consumers.py, phase_d_chance.py, conditional_law.py, ordinary_law.py: BODY replaced (CALLER_REFUSAL,
#    JAX_ONLY_CHANCE +caller_pick/+metronome, live line citations; DOMAIN_MODULES / KERNEL_MODULES gain caller_wire,
#    callers, 51 -> 53).
#  - chance_consumers_pins.py, phase_d_chance.py (DOMAIN_PINS), conditional_law.py (KERNEL_PINS), ordinary_law.py
#    (DOMAIN_PINS) and engine_source_frame_witness.py (SOURCE_PINS, 114 -> 116): MAPPINGS replaced (+caller_wire.py, +callers.py).
#  - Kept: chance_consumers.py's mappings, chance_consumers_pins.py's body, engine_source_frame_witness.py's body.
WAVE13_CERTIFIED={
 'chance_consumers.py':('2b0e0a3a0e0d18776d072ce888bdb93685a7f451877af813e710d0bc4c125991',
                        WAVE12_CERTIFIED['chance_consumers.py'][1]),
 'chance_consumers_pins.py':(WAVE12_CERTIFIED['chance_consumers_pins.py'][0],
                             '793d7e95ae88064dc4d00ac9d9ddf9823950886ec39a95d56da2effb415eb535'),
 'phase_d_chance.py':('92d25af7000e3ab218c74abb196a0622d5f5c2f721fe11e42db3c45a164fc2e9',
                      '793d7e95ae88064dc4d00ac9d9ddf9823950886ec39a95d56da2effb415eb535'),
 'conditional_law.py':('7c6bfe71ea7924c3330f287711e7459afdfc1df8d0c1ec8e9adc8e13c0168da3',
                       '376161a1465830217d7b6e6ec8a1f4270ce81dc1d2785370ac5d20b1fd567086'),
 'engine_source_frame_witness.py':(WAVE12_CERTIFIED['engine_source_frame_witness.py'][0],
                                   '648e453c700ea66b6b45a0776a3196031a781d602e9310754e53cdce9db1eaac'),
 'ordinary_law.py':('bfb90098a4813b087a4fc0c9cc94f581854157418e03b958042e8fb05615d8a4',
                    '080a4a66275b6cb812aae69d6f86697859d955e36e6b8f47d709301af8bded86'),
}
WAVE13_REPLACED=WAVE2_REPLACED
class DoubleEdgeSourceBindingTests(unittest.TestCase):
 def test_device_port_recertification_keeps_guards_and_inventory(self):
  # Re-certify the already integrated device/driver source, without changing
  # the consumer inventory, partition math, mapper or source-drift rejection.
  # Baseline: the integration commit main (#1819) merged into. Main certified b8092a85; after it, the
  # reviewed Fidelity R and B batches changed the chance_consumers.py and phase_d_chance.py bodies.
  # The other three files have the same body and mappings at both commits.
  baseline='0a3711dc9a833790a7b54547dda61cb4547cc88b'
  # Fidelity M2 (#1930, covered by its Opus review) re-certifies three bodies at its own reviewed commits; their
  # mappings are unchanged. 7cc1d9f6 changed chance_consumers.py's and phase_d_chance.py's CONSUMERS rows (Wrap's
  # duration on draws.{s}.7, Yawn's sleep on effect column 2, the Wrap and Perish pair ties on effect column 3) and
  # plan_for_state's draws[s][7] for a selected Wrap. 7476bce7 changed engine_source_frame_witness.py's Encore cutpoint
  # geometry (12 to 16, one per residual event). No later commit (M2's R1 included) changes these bodies.
  # §6 (the effect-coordinate chance proof) re-certifies four bodies and the pinned-file inventories at its own commits:
  # 72670171 and 3b0cc40e (plan_for_state's effect axes and SUSPENDED_ROOT_SAVED_BLOCKS, conditional_law's saved
  # effect block, residual_order.py in SOURCE_PINS and the domain lists) and 53dc3add (ordinary_law's effect bank).
  # Certify the integrated gate bodies and pin inventories at the merge commit.
  # The pin move's part 2 changes chance_consumers.py's and phase_d_chance.py's entry-tie declarations
  # (entry_ties.0 active on a non-resuming double voluntary switch; the drag and draws.1.10 reasons, their inactive
  # reasons worded neutrally) at b43ece52.
  # Its request law then joins the domain (DOMAIN_MODULES and every pinned-file inventory gain request_law.py) and the
  # host oracles' requested seats read it, changing chance_consumers.py's, phase_d_chance.py's and conditional_law.py's
  # bodies; all six files are certified at that commit, eae8a9b0.
  # The wave-1 integration re-certifies (WAVE1_CERTIFIED above; PRE_WAVE1_CERTIFIED keeps the values it replaces).
  # The wave-2 integration re-certifies again (WAVE2_CERTIFIED above; WAVE1_CERTIFIED keeps the values it replaces, and
  # its own classification against PRE_WAVE1_CERTIFIED is still asserted as history).
  # The wave-4..wave-11 integrations re-certify in sequence (WAVE11_CERTIFIED above; waves 2..10 are kept as history).
  # Python-version-independent content sha256 pins of (body UTF-8 source text excluding constant assigns,
  # mapping-keys JSON) for each certified file vs working tree.
  self.assertEqual(set(PRE_WAVE1_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(WAVE1_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(WAVE2_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(WAVE3_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(WAVE4_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(WAVE5_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(WAVE6_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(WAVE7_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(W17_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(W21_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(WAVE9_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(WAVE10_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(WAVE11_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(WAVE12_CERTIFIED),set(CERTIFIED_FILES))
  self.assertEqual(set(WAVE13_CERTIFIED),set(CERTIFIED_FILES))
  self.assertTrue({file for file,_ in WAVE1_REPLACED|WAVE2_REPLACED|WAVE3_REPLACED|WAVE4_REPLACED|WAVE5_REPLACED|WAVE6_REPLACED|WAVE7_REPLACED|W17_REPLACED|W21_REPLACED|WAVE9_REPLACED|WAVE10_REPLACED|WAVE11_REPLACED|WAVE12_REPLACED|WAVE13_REPLACED}<=set(CERTIFIED_FILES))
  actual={file:certified_digests(file) for file in CERTIFIED_FILES}
  # The two planners pin the same file inventories (SOURCE_PINS, DOMAIN_PINS), before and after waves 1-13.
  self.assertEqual(PRE_WAVE1_CERTIFIED['chance_consumers_pins.py'][1],PRE_WAVE1_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(WAVE1_CERTIFIED['chance_consumers_pins.py'][1],WAVE1_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(WAVE2_CERTIFIED['chance_consumers_pins.py'][1],WAVE2_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(WAVE3_CERTIFIED['chance_consumers_pins.py'][1],WAVE3_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(WAVE4_CERTIFIED['chance_consumers_pins.py'][1],WAVE4_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(WAVE5_CERTIFIED['chance_consumers_pins.py'][1],WAVE5_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(WAVE6_CERTIFIED['chance_consumers_pins.py'][1],WAVE6_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(WAVE7_CERTIFIED['chance_consumers_pins.py'][1],WAVE7_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(W17_CERTIFIED['chance_consumers_pins.py'][1],W17_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(WAVE9_CERTIFIED['chance_consumers_pins.py'][1],WAVE9_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(WAVE10_CERTIFIED['chance_consumers_pins.py'][1],WAVE10_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(WAVE11_CERTIFIED['chance_consumers_pins.py'][1],WAVE11_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(WAVE12_CERTIFIED['chance_consumers_pins.py'][1],WAVE12_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(WAVE13_CERTIFIED['chance_consumers_pins.py'][1],WAVE13_CERTIFIED['phase_d_chance.py'][1])
  self.assertEqual(actual['chance_consumers_pins.py'][1],actual['phase_d_chance.py'][1])
  for file in CERTIFIED_FILES:
   for name,got,old,wave1,wave2,wave3,wave4,wave5,wave6,wave7,w17,w21,wave9,wave10,wave11,wave12,want in zip(('body','mappings'),actual[file],PRE_WAVE1_CERTIFIED[file],
                                                                              WAVE1_CERTIFIED[file],WAVE2_CERTIFIED[file],WAVE3_CERTIFIED[file],
                                                                              WAVE4_CERTIFIED[file],WAVE5_CERTIFIED[file],WAVE6_CERTIFIED[file],
                                                                              WAVE7_CERTIFIED[file],W17_CERTIFIED[file],W21_CERTIFIED[file],WAVE9_CERTIFIED[file],
                                                                              WAVE10_CERTIFIED[file],WAVE11_CERTIFIED[file],WAVE12_CERTIFIED[file],WAVE13_CERTIFIED[file]):
    with self.subTest(file=file,part=name):
     # History: the wave-1 generation's classification against the pre-wave-1 one (both reviewed, both kept).
     if (file,name) in WAVE1_REPLACED:
      # Wave 1 declared this component changed: its value really superseded the old certification ...
      self.assertNotEqual(wave1,old,(file,name))
      self.assertNotEqual(got,old,f'{file} {name}: declared changed by wave 1 but still equals {old}')
     else:
      self.assertEqual(wave1,old,f'{file} {name}: not a declared wave-1 replacement, so it must keep {old}')
     # History: the wave-2 generation's classification against the wave-1 one (both reviewed, both kept).
     if (file,name) in WAVE2_REPLACED:
      self.assertNotEqual(wave2,wave1,(file,name))
      self.assertNotEqual(got,wave1,f'{file} {name}: declared changed by wave 2 but still equals {wave1}')
     else:
      self.assertEqual(wave2,wave1,f'{file} {name}: not a declared wave-2 replacement, so it must keep {wave1}')
     # History: the wave-3 generation against the wave-2 one (reviewed, kept).
     if (file,name) in WAVE3_REPLACED:
      self.assertNotEqual(wave3,wave2,(file,name))
     else:
      self.assertEqual(wave3,wave2,f'{file} {name}: not a declared wave-3 replacement, so it must keep {wave2}')
     # History: the wave-4 generation against the wave-3 one (reviewed, kept).
     if (file,name) in WAVE4_REPLACED:
      self.assertNotEqual(wave4,wave3,(file,name))
     else:
      self.assertEqual(wave4,wave3,f'{file} {name}: not a declared wave-4 replacement, so it must keep {wave3}')
     # History: the wave-5 generation against the wave-4 one (reviewed, kept).
     if (file,name) in WAVE5_REPLACED:
      self.assertNotEqual(wave5,wave4,(file,name))
     else:
      self.assertEqual(wave5,wave4,f'{file} {name}: not a declared wave-5 replacement, so it must keep {wave4}')
     # History: the wave-6 generation against the wave-5 one (reviewed, kept).
     if (file,name) in WAVE6_REPLACED:
      self.assertNotEqual(wave6,wave5,(file,name))
     else:
      self.assertEqual(wave6,wave5,f'{file} {name}: not a declared wave-6 replacement, so it must keep {wave5}')
     # History: the wave-7 generation against the wave-6 one (reviewed, kept).
     if (file,name) in WAVE7_REPLACED:
      self.assertNotEqual(wave7,wave6,(file,name))
     else:
      self.assertEqual(wave7,wave6,f'{file} {name}: not a declared wave-7 replacement, so it must keep {wave6}')
     if (file,name) in W17_REPLACED:
      self.assertNotEqual(w17,wave7,(file,name))
     else:
      self.assertEqual(w17,wave7,(file,name))
     if (file,name) in W21_REPLACED:
      self.assertNotEqual(w21,w17,(file,name))
     else:
      self.assertEqual(w21,w17,(file,name))
     if (file,name) in WAVE9_REPLACED:
      self.assertNotEqual(wave9,w21,(file,name))
     else:
      self.assertEqual(wave9,w21,(file,name))
     # History: the wave-10 generation (W24 M10 + W20 unrefusal) against wave 9, on the live bytes.
     if (file,name) in WAVE10_REPLACED:
      self.assertNotEqual(wave10,wave9,(file,name))
     else:
      self.assertEqual(wave10,wave9,f'{file} {name}: not a declared wave-10 replacement, so it must keep {wave9}')
     # History: the wave-11 generation (W26 M13) against wave 10 (reviewed, kept).
     if (file,name) in WAVE11_REPLACED:
      self.assertNotEqual(wave11,wave10,(file,name))
     else:
      self.assertEqual(wave11,wave10,f'{file} {name}: not a declared wave-11 replacement, so it must keep {wave10}')
     # History: the wave-12 generation (W27 M15) against wave 11 (reviewed, kept).
     if (file,name) in WAVE12_REPLACED:
      self.assertNotEqual(wave12,wave11,(file,name))
     else:
      self.assertEqual(wave12,wave11,f'{file} {name}: not a declared wave-12 replacement, so it must keep {wave11}')
     # Current: the wave-13 generation (W25 M12) against wave 12, on the live bytes.
     if (file,name) in WAVE13_REPLACED:
      self.assertNotEqual(got,wave12,f'{file} {name}: declared changed by wave 13 but still equals {wave12}')
      if want==REFERENCE_NEEDED:
       self.fail(f'PLACEHOLDER NOT INSTALLED (REFERENCE NEEDED): {PRINT_CERTIFIED}  (prints WAVE13_CERTIFIED[{file!r}] '
                 f'{name}; replaces {wave12})')
      self.assertNotEqual(want,wave12,(file,name))
     else:
      self.assertEqual(want,wave12,f'{file} {name}: not a declared wave-13 replacement, so it must keep {wave12}')
     self.assertEqual(got,want,(file,name))
 def test_all_three_domain_guards_and_every_owned_mapping_pin(self):
  # Gen 3 enrolments, each in its sorted position: formula_moves (W03), ohko (OHKO enrolment), side_conditions (W04),
  # random_power (W03b), residual_volatiles (wave-1 integration, W13: after residual_order), held_extra, markers and
  # multihit (wave-2 integration, W05: 35 -> 38), berries and power_markers (Rage / Leppa batch: 38 -> 40),
  # future_attack (W08) and gated_moves (W12, wave 3: 40 -> 42), stockpile (W16, wave 4: 42 -> 43),
  # locked_moves (W06, wave 5: 43 -> 44), two_turn (W07, wave 6: 44 -> 45), restrictions (W10, wave 7: 45 -> 46),
  # party_order + special_damage (W17: 46 -> 48), item_transfer (W24, wave 10: 48 -> 49), copy_moves (W26, wave 11: 49 -> 50),
  # reflect_steal (W27, wave 12: 50 -> 51), and caller_wire + callers (W25, wave 13: 51 -> 53).
  modules='absorption action_history baton berries caller_wire callers combat copy_moves critical damage_moves effects encore entry focus_punch forecast formula_moves future_attack gated_moves held_extra infatuation item_transfer items linked_traps locked_moves markers mechanics multihit ohko party_order phazing power_markers pressure pursuit random_power reflect_steal request_law residual_order residual_volatiles restrictions secondary self_destruct side_conditions sleep_talk solar_beam special_damage state stockpile sustain transform transition two_turn variable_moves weather'.split()
  self.assertEqual(modules,sorted(modules))
  self.assertEqual(len(modules),len(set(modules)))
  self.assertEqual(len(modules),53)
  # the production module lists the gates walk name exactly these modules, in this order
  from tests._source_pins import modules as module_list
  for file,name in [('chance_consumers.py','DOMAIN_MODULES'),('phase_d_chance.py','DOMAIN_MODULES'),('conditional_law.py','KERNEL_MODULES')]:self.assertEqual(module_list(file,name),modules,(file,name))
  # the per-module domain pins (they replaced one KERNEL_SHA256 / DOMAIN_SHA256 over these modules): every module, in order
  domain=[(n+'.py',hashlib.sha256((ROOT/'gpu_engine'/(n+'.py')).read_bytes()).hexdigest())for n in modules]
  for file,key in [('conditional_law.py','KERNEL_PINS'),('chance_consumers_pins.py','DOMAIN_PINS'),('ordinary_law.py','DOMAIN_PINS'),('phase_d_chance.py','DOMAIN_PINS')]:self.assertEqual(list(constant(file,key).items()),domain,(file,key))
  for file,key in [('engine_source_frame_witness.py','SOURCE_PINS'),('chance_consumers_pins.py','SOURCE_PINS'),('conditional_law.py','MAPPING_PINS'),('ordinary_law.py','MAPPING_PINS')]:
   for name,want in constant(file,key).items():self.assertEqual(hashlib.sha256((ROOT/'gpu_engine'/name).read_bytes()).hexdigest(),want,(file,name))
 def test_literal_only_repair_leaves_all_guard_and_helper_bodies_exact(self):
  # This regression binds the historical repair, not later reviewed source batches.
  # Current source pins/domains are independently checked above.
  for file in ('chance_consumers.py','ordinary_law.py'):
   old=ast.parse(subprocess.check_output(['git','show',BASE+':gpu_engine/'+file],cwd=ROOT,text=True));new=ast.parse(subprocess.check_output(['git','show',REPAIR+':gpu_engine/'+file],cwd=ROOT,text=True))
   def body(t):return [ast.dump(n)for n in t.body if not(isinstance(n,ast.Assign)and any(isinstance(x,ast.Name)and x.id in ('DOMAIN_SHA256','MAPPING_PINS')for x in n.targets))]
   self.assertEqual(body(old),body(new),file)
  for file in ('engine_no_damage_callbacks.py','engine_recoil_callbacks.py','engine_kernel_frame_risk.py','engine_source_frame_witness.py','transition.py','conditional_law.py','engine_full_v4_event_device.py','engine_lifecycle_event_device.py','engine_execution_completeness.py','engine_retained_encoder_driver.py','state.py'):
   self.assertEqual(subprocess.check_output(['git','show',REPAIR+':gpu_engine/'+file],cwd=ROOT),subprocess.check_output(['git','show',BASE+':gpu_engine/'+file],cwd=ROOT),file)
if __name__=='__main__':
 import sys
 if sys.argv[1:]==['--print-certified']:
  # Prints the current values, one line per certified file: name, body sha256, mappings sha256 (wave 11: the values
  # WAVE11_CERTIFIED needs; only its declared WAVE11_REPLACED components are new, the others must equal WAVE10_CERTIFIED).
  for file in CERTIFIED_FILES:print(file,*certified_digests(file))
 else:unittest.main()
