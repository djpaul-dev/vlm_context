"""V1 Stage 2: the phrase lists for matching COCO captions, internals/data/coco_synonyms.json.

    python -I -B internals/scripts/v1_coco_synonyms.py      (standard library, under a second)

Start: the CHAIR list (data/synonyms.txt of LisaAnne/Hallucination on GitHub, saved in ~/vlm_context_data/chair).
Every CHAIR phrase is kept. Each category has three lists:
  names   the phrase names X or a kind of X ("sofa" for couch, "seagull" for bird)
  maybe   the phrase may refer to X, or implies it ("orange", "desk" for dining table, "skier" for skis)
  other   the phrase contains a word of X and means something else ("jet ski", "apple laptop", "mickey mouse")
A caption names X if it has a phrase of `names`. It is silent on X only if it has no phrase of `names` or `maybe`.
A category can be an absent item only if every caption of the image is silent on it.
Added to CHAIR: plurals, spelling variants found in the captions, and the name used in the question.

Matching is on whole phrases, per category, from the left, the longest first. For category X the phrases are its
three lists and the names of every other category, so "hot dog" hides "dog" and "teddy bear" hides "bear", while
"tennis ball", which may hint at a tennis racket, still names a ball.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHAIR = Path.home() / "vlm_context_data" / "chair" / "synonyms.txt"
OUT = REPO / "internals" / "data" / "coco_synonyms.json"
RENAME = {"tv": "television", "hair drier": "hair dryer", "sports ball": "ball", "remote": "remote control", "mouse": "computer mouse", "skis": "pair of skis"}

# CHAIR phrases that can mean something other than X
DEMOTE = {
    "bicycle": "unicycle, minibike, trike", "car": "cab", "bus": "trolley", "train": "caboose, tramway", "truck": "hauler", "boat": "liner",
    "traffic light": "street light, streetlight", "bird": "turkey", "dog": "brindle", "horse": "mustang, bronc, bronco, foal", "sheep": "goat",
    "cow": "oxen, ox, calf, buffalo, bull, zebu, bison", "bear": "panda", "handbag": "wallet, briefcase", "tie": "bow", "skis": "ski",
    "surfboard": "longboard, skimboard, shortboard, wakeboard", "knife": "knive", "bowl": "container", "sandwich": "burger, sub, cheeseburger, hamburger",
    "orange": "orange", "donut": "bagel", "cake": "pancake", "chair": "seat, stool", "couch": "recliner", "dining table": "desk", "toilet": "urinal, lavatory",
    "tv": "monitor", "laptop": "computer, notebook, lenovo", "cell phone": "telephone, phon", "oven": "stovetop, stove, stove top oven", "refrigerator": "freezer"}
# added phrases that name X: spelling variants and the name in the question
ADD = {
    "bicycle": "bi cycle", "car": "race car, police car", "motorcycle": "dirt bike, motor scooter, motorcyle, motorycle, motorcylce, motocycle", "airplane": "airliner, aeroplane, air craft, jet plane",
    "train": "locomotive train", "truck": "fire truck, pick up truck", "boat": "sail boat, speed boat, row boat, tug boat, house boat", "traffic light": "signal light",
    "fire hydrant": "fire plug, hydrand, hyrdant", "stop sign": "stopsign", "bird": "penguin, eagle, hawk, sea gull", "dog": "sheep dog, bull dog", "bear": "polar bear, bear cub",
    "backpack": "back pack, rucksack", "handbag": "hand bag", "tie": "necktie, neck tie, bowtie", "suitcase": "luggage bag, suitecase, luguage", "frisbee": "frisby, frizbee, frisbe, frisbie, fristbee, fribee, frizbe",
    "skis": "pair of skis", "snowboard": "snow board", "skateboard": "skate board", "surfboard": "surf board, surboard", "sports ball": "tennis ball, soccer ball", "baseball glove": "baseball mitt, catchers mitt, catcher's mitt",
    "tennis racket": "tennis racquet, racquet, tennis raquet, raquet", "wine glass": "wineglass", "orange": "orange slice, slice of orange, orange fruit, sliced orange, mandarin orange",
    "broccoli": "brocolli, brocoli, broccolli, brocolli", "hot dog": "hotdog", "donut": "dough nut, donught", "cake": "cup cake, birthday cake", "chair": "armchair, arm chair",
    "couch": "love seat, sofa couch", "potted plant": "house plant, pot plant", "dining table": "dining room table, kitchen table, dinner table", "toilet": "toilet bowl, toilet seat, toiet, tolet",
    "tv": "telivision, televsion, tele vision, tv set, tv screen, flat screen tv, flatscreen tv", "laptop": "lap top, notebook computer, mac book", "mouse": "computer mouse", "keyboard": "key board, keyoard",
    "remote": "remote control, remote controller, wii remote", "cell phone": "smart phone, cellular phone, flip phone, camera phone, i phone", "microwave": "microwave oven",
    "bus": "busses", "sandwich": "sandwhich", "banana": "bannana", "giraffe": "girrafe", "person": "persons, parent, diner, hiker, defender",
    "refrigerator": "refridgerator, refrigerater", "scissors": "scissor, pair of scissors", "teddy bear": "stuffed bear, stuffed teddy bear",
    "hair drier": "hair dryer, blow dryer, blow drier, blowdryer, hairdrier", "toothbrush": "tooth brush"}
# added phrases that may refer to X
MAYBE = {
    "person": "someone, somebody, anyone, crowd, group, couple, family, team, catcher, batter, surfer, spectator, audience, pedestrian, cyclist, motorcyclist, "
              "toddler, infant, hand, umpire, referee, audience, athlete, customer, everyone, face, individual, human, staff, crew, class, pilot, rancher, vendor, tourist, friend, teen, figure",
    "motorcycle": "bike, cycle", "bicycle": "cycle, tricycle", "car": "toy car, vehicle, traffic", "truck": "vehicle, fire engine, semi, tractor trailer, trailer, truck stop, traffic",
    "bus": "double decker, vehicle, bus stop, bus station, bus terminal, bus depot, bus driver, bus shelter, bus lane, coach, traffic", "boat": "boat house, boat dock, boat yard, boat ramp, raft, gondola",
    "train": "tram, subway, monorail, train station, train track, train platform, train yard, train stop, train depot, train tunnel, train rail, train car, rail car, railroad car, engine, street car, streetcar, trolley",
    "traffic light": "signal, light, red light, green light", "stop sign": "sign, street sign, road sign", "parking meter": "meter", "bench": "workbench, work bench", "airplane": "plane wing, glider",
    "bird": "chicken, hen, crane, rubber duck, chick", "cow": "steer, livestock, herd", "sheep": "livestock, herd, flock", "horse": "donkey, mule, carriage", "bear": "cub",
    "backpack": "bag, pack", "handbag": "bag, tote, pocketbook", "suitcase": "bag, trunk, baggage", "umbrella": "parasol, unbrella", "frisbee": "disc, disk", "snowboard": "board", "skateboard": "board",
    "skis": "skies", "surfboard": "board, boogie board, bodyboard, body board, paddle board", "sports ball": "baseball, football, basketball, softball, volleyball", "kite": "parachute, para sail, parasail",
    "baseball bat": "bat, ball bat, base ball bat", "baseball glove": "glove, mitt, baseball gear", "wine glass": "glass, goblet, champagne, wine, stemware", "cup": "mug, glass, coffee, tea, beverage, drink",
    "bottle": "beer, flask, wine", "fork": "silverware, utensil, cutlery, flatware, place setting", "knife": "silverware, utensil, cutlery, flatware, place setting, blade, cleaver",
    "spoon": "silverware, utensil, cutlery, flatware, place setting, ladle, spatula", "bowl": "dish", "banana": "fruit, plantain", "apple": "fruit", "orange": "fruit, tangerine, clementine, orange juice, citrus",
    "sandwich": "panini, wrap, hoagie, sub sandwich, bun", "broccoli": "vegetable, veggie, greens", "carrot": "vegetable, veggie", "hot dog": "sausage, frank, bratwurst, chili dog, corn dog, bun, hotdog stand, hot dog stand",
    "pizza": "pie", "donut": "pastry, dessert", "cake": "dessert, pastry", "chair": "wheelchair, wheel chair, bench, furniture, lawn chair", "couch": "furniture, bench", "potted plant": "plant, flower, flower pot, flowerpot, planter, potted tree, fern",
    "vase": "pot, jar, urn, pitcher, flower pot, flowerpot", "bed": "bunk, mattress, dog bed, crib, futon", "toilet": "toilet paper, toilette, bidet",
    "dining table": "picnic table, coffee table, pool table, end table, side table, night table, computer table, bedside table, ping pong table, tabletop, table top, table cloth, tablecloth, furniture, nightstand, workbench",
    "tv": "flat screen, flatscreen, screen, computer monitor, computer screen", "laptop": "electronics, computer screen, computer monitor, desktop computer", "mouse": "electronics", "keyboard": "electronics, computer, laptop, piano",
    "remote": "controller, wii controller, game controller, wiimote", "cell phone": "mobile, blackberry, mobile device, device, electronics",
    "microwave": "appliance, toaster oven", "oven": "range, appliance, toaster oven, stove top", "toaster": "toaster oven, appliance", "sink": "basin, wash basin, washbasin, faucet", "refrigerator": "appliance, frig",
    "book": "magazine, bookshelf, book shelf, bookcase, book case, novel, notebook, book store", "scissors": "shears", "teddy bear": "stuffed animal, stuffed toy, teddy, plush, toy bear, bear, toy",
    "hair drier": "dryer, drier", "toothbrush": "brush"}
# added after ranking the words that are over-represented in captions the first version called silent, per category, over all
# of val2017 (captions and labels only, no model): people and activities that imply X, hypernyms, spellings
IMPLIED = {
    "bicycle": "bicyclist, cyclist, biker, biking, cycling, bike rider, bike ride", "motorcycle": "motorcyclist, biker, motorcycling, bike rider, three wheeler",
    "bus": "van, buss", "truck": "van, minivan, cargo van, pickup", "car": "driver", "bench": "picnic table, bleacher", "horse": "horseback, jockey, equestrian, polo, animal",
    "bird": "animal, flock", "cat": "animal, pet, kitten", "dog": "animal, pet", "sheep": "animal", "cow": "animal", "elephant": "animal", "bear": "animal", "zebra": "animal", "giraffe": "animal",
    "handbag": "brief case", "suitcase": "briefcase, brief case, carry on, luggage cart", "tie": "suit, tuxedo, tux, formal wear, formal attire", "backpack": "luggage",
    "skis": "skier, skiing, skiis, skiier, skied, snow skier, cross country", "snowboard": "snowboarder, snowboarding, snow boarder, snow boarding, boarder",
    "sports ball": "soccer, tennis, rugby, golf, polo, bowling, soccer player, tennis player, tennis racket, tennis racquet, tennis raquet, baseball player, football player, basketball player, baseball game, "
                   "batter, pitcher, catcher, pitch, baseball bat",
    "kite": "para, parasailing, para sailing, para sailer, paraglider, para glider, paragliding, para gliding, kitesurfing, kite surfer, kite surfing, kite boarding, kite boarder, windsurfing, wind surfing, kits",
    "baseball bat": "baseball, batter, batting, hitter, baseball player, baseball game, softball, base ball", "baseball glove": "baseball, catcher, pitcher, umpire, fielder, outfielder, infielder, baseman, baseball player, "
                   "baseball game, softball, base ball, batter", "skateboard": "skateboarder, skateboarding, skate boarder, skate boarding, skater, skating, boarder, skate",
    "surfboard": "surfer, surfing, surf, surfs, surfed, windsurfing, wind surfing, wind surfer, windsurfer, body boarding, paddle boarding, kite surfer, kite surfing, kitesurfing",
    "tennis racket": "tennis, tennis player, tennis ball, badminton, racquetball", "bottle": "beverage, drink, soda, condiment", "cup": "soda, juice, milk, saucer", "knife": "cutting, cuts, slicing, carving",
    "bowl": "soup, cereal", "sandwich": "bagel, bread, toast", "pizza": "flatbread, flat bread", "donut": "baked good, sweet", "cake": "desert, muffin, birthday, baked good, sweet, pie, brownie",
    "couch": "booth", "bed": "bedroom, hotel room, blanket, comforter, bedding", "tv": "computer, desktop, desktop computer, laptop computer, video game",
    "laptop": "electronic, desktop", "mouse": "computer, desktop computer, laptop computer, notebook computer", "keyboard": "laptop computer, notebook computer, desktop computer, computer monitor, computer desk, computer screen, desktop",
    "remote": "wii, nintendo, nintendo wii, video game, video, game console, gaming", "cell phone": "selfie, texting, camera, electronic", "oven": "cooker", "sink": "fixture, vanity",
    "refrigerator": "icebox, ice box, cooler", "book": "reading, shelf, paperwork", "clock": "big ben, clocktower", "vase": "pottery, ceramic", "toothbrush": "brushing, brushing teeth, teeth",
    "hair drier": "drying, blow drying"}
NAMES2 = {"fire hydrant": "fireplug", "stop sign": "stop sighn", "toilet": "toliet", "tv": "t v"}
# phrases that contain a word of X and mean something else. They hide that word for X only.
OTHER = {
    "car": "container car, passenger car, box car, cable car, subway car, train car, rail car, railroad car, street car, traffic cone, traffic sign, traffic circle", "truck": "traffic cone, traffic sign, traffic circle",
    "bus": "traffic cone, traffic sign, traffic circle", "chair": "car seat, chair lift", "sports ball": "ball cap", "horse": "horse shoe", "cow": "cow boy, cow girl", "skis": "jet ski", "airplane": "jet ski", "dog": "chili dog, corn dog, hot dog stand, hotdog stand", "bear": "toy bear",
    "apple": "apple laptop, apple computer, apple logo, apple mouse, apple keyboard, apple product, apple iphone, apple phone, apple ipad, apple ipod, apple device, apple store, apple tv, apple macbook, apple imac, "
             "apple monitor, apple brand, big apple, pine apple",
    "mouse": "mickey mouse, minnie mouse", "remote": "remote area, remote location, remote island", "book": "book bag", "cup": "world cup, coffee table", "bowl": "super bowl",
    "cell phone": "phone booth, pay phone, payphone, phone pole, telephone pole, telephone booth, telephone wire, telephone line", "bed": "flower bed, truck bed, river bed, bed of",
    "dining table": "table tennis", "tennis racket": "table tennis",
    "traffic light": "light pole, light house, light fixture, light bulb, light blue, light brown, light green, light colored, light switch"}
MAYBE2 = {"sports ball": "ball game, ball player, ball field, ball park, ball boy, base ball, ball bat, base ball bat, table tennis", "dog": "dog bed, dog house", "car": "car seat", "mouse": "mouse pad, mousepad", "remote": "remote controlled",
          "cup": "cup holder", "bottle": "bottle cap", "bed": "bed spread", "apple": "apple pie"}
IRREGULAR = {"man": "men", "woman": "women", "child": "children", "person": "people", "goose": "geese", "ox": "oxen", "mouse": "mice", "knife": "knives", "pocketknife": "pocketknives",
             "calf": "calves", "policeman": "policemen", "serviceman": "servicemen", "grandchild": "grandchildren", "gentleman": "gentlemen", "lady": "ladies", "baby": "babies"}
SAME = {"sheep", "cattle", "luggage", "scissors", "skis", "people", "children", "oxen", "knive", "someone", "somebody", "anyone", "everyone", "silverware", "cutlery", "flatware", "stemware", "staff", "citrus",
        "furniture", "baggage", "livestock", "electronics", "greens", "traffic", "soccer", "tennis", "baseball", "softball", "golf", "polo", "rugby", "skiis", "skied", "surfs", "surfed", "cuts", "para", "kits",
        "biking", "cycling", "motorcycling", "horseback", "skiing", "snowboarding", "parasailing", "paragliding", "kitesurfing", "windsurfing", "batting", "skateboarding", "skating", "surfing", "boarding", "sailing", "gliding",
        "bowling", "slicing", "carving", "bedding", "gaming", "texting", "reading", "paperwork", "pottery", "brushing", "teeth", "drying", "badminton", "racquetball", "desert", "wii", "nintendo", "t v"}


def split(s):
    return [w.strip() for w in s.split(",") if w.strip()]


def norm(s):
    return " ".join(s.lower().replace("-", " ").replace("’", "'").split())


def plural(p):
    """The phrase with its last word in the plural ('slice of orange' and 'pair of skis' by their first noun)."""
    if " of " in p:
        a, b = p.split(" of ", 1)
        return f"{plural(a)} of {b}" if b else p
    *rest, w = p.split()
    if w in SAME or w.endswith("'s"):
        out = w
    elif w in IRREGULAR:
        out = IRREGULAR[w]
    elif w.endswith("shelf"):
        out = w[:-1] + "ves"
    elif re.search(r"(s|x|z|ch|sh)$", w):
        out = w + "es"
    elif re.search(r"[^aeiou]y$", w):
        out = w[:-1] + "ies"
    else:
        out = w + "s"
    return " ".join(rest + [out])


def build():
    raw = CHAIR.read_text()
    lines = [[norm(w) for w in split(x)] for x in raw.splitlines() if x.strip()]
    assert len(lines) == 80, len(lines)
    cats = {}
    for words in lines:
        c = words[0]
        low, extra = {norm(w) for w in split(DEMOTE.get(c, ""))}, [norm(w) for w in split(MAYBE.get(c, "")) + split(IMPLIED.get(c, "")) + split(MAYBE2.get(c, ""))]
        assert low <= set(words), (c, low - set(words))
        names = [w for w in dict.fromkeys(words + [norm(w) for w in split(ADD.get(c, "")) + split(NAMES2.get(c, ""))] + [RENAME.get(c, c)]) if w not in low]
        maybe = [w for w in dict.fromkeys([w for w in words if w in low] + extra) if w not in names]
        wide = lambda ws: list(dict.fromkeys(v for w in ws for v in (w, plural(w))))  # noqa: E731
        n = wide(names)
        m = [w for w in wide(maybe) if w not in n]
        cats[c] = dict(x=RENAME.get(c, c), names=n, maybe=m, other=[w for w in wide([norm(w) for w in split(OTHER.get(c, ""))]) if w not in n and w not in m])
    # 'orange' is in its own question, but alone it is mostly a colour: the plural names the fruit
    cats["orange"]["names"] = [w for w in cats["orange"]["names"] if w != "orange"] + ["oranges"]
    cats["orange"]["maybe"] = ["orange"] + [w for w in cats["orange"]["maybe"] if w not in ("orange", "oranges")]
    return dict(source="CHAIR, data/synonyms.txt of github.com/LisaAnne/Hallucination (master)", sha256=hashlib.sha256(raw.encode()).hexdigest(),
                rule=__doc__.split("\n\n", 2)[2].strip(), categories=cats)


class Matcher:
    """names(text) and near(text): the categories a caption names, and those it names or may refer to."""

    def __init__(self, table):
        cats = table["categories"]
        named = {w for d in cats.values() for w in d["names"]}
        self.kind = {}                                     # phrase -> {category: names, maybe or other}
        for c, d in cats.items():
            for k in ("other", "maybe", "names"):
                for w in d[k]:
                    self.kind.setdefault(w, {})[c] = k
        self.named, self.longest = named, max(len(w.split()) for w in self.kind)

    def hits(self, text):
        """{category: [(phrase, names or maybe), ...]} in reading order."""
        raw = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", norm(text))
        bare = [w.split("'")[0] for w in raw]              # "giraffe's" is a giraffe
        at = []                                            # per position: the known phrases that start there, longest first
        for i in range(len(raw)):
            here = []
            for n in range(min(self.longest, len(raw) - i), 0, -1):
                w = next((x for x in (" ".join(raw[i:i + n]), " ".join(bare[i:i + n])) if x in self.kind), None)
                if w:
                    here.append((n, w))
            at.append(here)
        out = {}
        for c in {c for here in at for _, w in here for c in self.kind[w]}:
            i = 0
            while i < len(at):
                got = next(((n, w) for n, w in at[i] if c in self.kind[w] or w in self.named), None)
                if got is None:
                    i += 1
                    continue
                k = self.kind[got[1]].get(c)
                if k in ("names", "maybe"):
                    out.setdefault(c, []).append((got[1], k))
                i += got[0]
        return out

    def names(self, text):
        return {c for c, h in self.hits(text).items() if any(k == "names" for _, k in h)}

    def near(self, text):
        return set(self.hits(text))


TESTS = [   # caption, categories it names, categories it must also be near to, categories it must not be near to
    ("A hot dog with mustard in a bun", {"hot dog"}, set(), {"dog"}),
    ("Two hotdogs and a corn dog", {"hot dog"}, set(), {"dog"}),
    ("A stuffed teddy bear on a bed", {"teddy bear", "bed"}, set(), {"bear"}),
    ("A polar bear swimming", {"bear"}, set(), {"teddy bear"}),
    ("An orange cat next to a bus stop", {"cat"}, {"orange", "bus"}, set()),
    ("A bowl of oranges", {"bowl", "orange"}, set(), set()),
    ("A man on a ski slope", {"person"}, {"skis"}, set()),
    ("A pair of skis in the snow", {"skis"}, set(), set()),
    ("A train station with no people", {"person"}, {"train"}, set()),
    ("The man rides a dirt-bike", {"person", "motorcycle"}, set(), {"bicycle"}),
    ("A tennis racquet and a tennis ball", {"tennis racket", "sports ball"}, set(), set()),
    ("An apple laptop on a desk", {"laptop"}, {"dining table"}, {"apple"}),
    ("Some knives, forks, and geese", {"knife", "fork", "bird"}, set(), set()),
    ("A computer mouse and a TV remote control", {"mouse", "tv", "remote"}, set(), {"laptop"}),
    ("A microwave oven above the stove", {"microwave"}, {"oven"}, set()),
    ("a toilet seat", {"toilet"}, set(), {"chair"}),
    ("A skier in a race", {"person"}, {"skis"}, {"snowboard"}),
    ("A baseball player swings a base ball bat", {"person"}, {"baseball bat", "sports ball", "baseball glove"}, set()),
    ("The dog's bowl next to a bike rider", {"dog", "bowl", "person"}, {"bicycle", "motorcycle"}, set()),
    ("People wait at the bus stop", {"person"}, {"bus"}, {"stop sign"}),
    ("A jet ski and a surfboard", {"surfboard"}, set(), {"skis"}),
    ("A tennis player on a tennis court", {"person"}, {"tennis racket", "sports ball"}, set()),
    ("The surfer rides a wave", set(), {"person", "surfboard"}, set()),
    ("Various fruits below the bookshelves", set(), {"banana", "apple", "orange", "book"}, set()),
    ("A man with a brief case", {"person"}, {"suitcase", "handbag"}, set()),
    ("Two men playing a video game", {"person"}, {"remote", "tv"}, {"sports ball"}),
    ("Passengers board a double decker bus", {"person", "bus"}, {"snowboard"}, set()),
]


if __name__ == "__main__":
    t = build()
    m = Matcher(t)
    for text, want, near, not_near in TESTS:
        got, wide = m.names(text), m.near(text)
        assert got == want and near <= wide and not (not_near & wide), (text, got, want, wide)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(t, indent=1) + "\n")
    n = {k: sum(len(c[k]) for c in t["categories"].values()) for k in ("names", "maybe", "other")}
    print(f"{OUT}: 80 categories; phrases: names {n['names']}, maybe {n['maybe']}, other {n['other']}; {len(TESTS)} tests pass")
    if len(sys.argv) > 1:
        for c in sys.argv[1:]:
            print(c, json.dumps(t["categories"][c]))
