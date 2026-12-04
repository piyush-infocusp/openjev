"""public_sector/entity_alignment/canonical_entity: SYNTHETIC rows -> data_v3/canonical_entity/{train,val}.jsonl.

The bench rows (2,222) are Dutch BRP-style person records: one query_record and 2..255 candidate records, gold = the
same person under a changed address / birth date off by a few days / initial instead of first name / small typos;
the distractors are random people. The upstream dataset is private, so rows are generated here from scratch with
hand-written Dutch name / place / street vocabulary (Faker is not installed). Nothing is copied from a bench row.

Perturbation rates were measured on the bench (query -> gold, raw records before the Qwen paraphrase):
  address block (straat, huisnummer, postcode, woonplaats together) 61%   birth date 53%   voornamen 20%
  achternaam 4%   tussenvoegsel 3%   never changed: geboorteplaats, geboorteland, geslacht, nationaliteit, verblijfstitel.
  birth date: +-1..3 days ~70%, year +-1/2 same month-day ~20%, YYYY-DD-MM swap ~8%, other ~5%.
Query-only paraphrase noise like the bench: every non-EU verblijfstitel is reworded (own wordings), ~2% of rows wrap one
text field in a sentence. Distractors are random people (shared-surname rate ~1%, birthplace ~0). A tagged minority
(~12%, ids `synth-entity-hn-*`) adds hard negatives that each break a never-changed field.
Candidate counts are uniform over {2,4,8,16,32,64,128,255}, gold position uniform (shuffle in make_row), instructions
sampled from the bench instruction distribution. Dedupe vs the held-out set uses the v2 MinHash.

    .venv/bin/python -I converters/v3/synth_canonical_entity.py
"""
import collections
import datetime
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

N_TRAIN, N_VAL = 10_000, 500
STRATA = [2, 4, 8, 16, 32, 64, 128, 255]
PER_STRATUM = 1_420                      # oversample (~11,360) before dedupe / trim to 10,500
HN_RATE = 0.12
SLUG = "canonical_entity"
FIELDS = ["achternaam", "geboortedatum", "geboorteland", "geboorteplaats", "geslacht", "huisnummer", "nationaliteit",
          "postcode", "record_id", "straatnaam", "tussenvoegsel", "verblijfstitel", "voornamen", "woonplaats"]

# ------------------------------------------------------------------ vocabulary (hand-written)
FIRST_M = """Jan Piet Klaas Henk Willem Kees Johan Hans Dirk Gerrit Cornelis Jacob Pieter Hendrik Marcel Peter Martijn Rob Erik
Ruud Frank Bas Joost Sander Thijs Maarten Bram Daan Sem Lucas Milan Finn Luuk Jesse Noah Levi Stijn Ties Jelle Gijs Wouter Tom
Tim Niels Rick Patrick Dennis Michel Ronald Wim Arjan Koen Ruben Teun Tijn Mees Jasper Floris Joep Guus Hugo Olaf Rens Siem
Mohamed Ahmed Youssef Omar Karim Ali Hassan Mustafa Ibrahim Samir Yassin Nabil Younes Bilal Reza Emre Murat Burak Kemal Deniz
Marek Tomasz Piotr Pawel Andrzej Jakub Lukas Stefan Uwe Jens Klaus Dieter Matthias Florian Henri Pierre Luc Antoine Jules
Raj Ravi Sanjay Dev Anil Rajesh Kofi Kwame Abdi Ismail Daniel David Michael Thomas Robert Andrew Mark Paul Simon Ethan""".split()
FIRST_F = """Maria Anna Johanna Cornelia Elisabeth Wilhelmina Hendrika Petra Ingrid Monique Sandra Linda Karin Marianne Yvonne
Jolanda Marloes Anouk Sanne Lisa Emma Julia Sophie Fleur Eva Lotte Noor Tessa Femke Iris Nienke Esther Saskia Marieke Lieke
Roos Mila Sara Zoe Lynn Isa Nina Lara Jasmijn Floor Maud Hanneke Josephine Gerda Trijntje Geertje Fenna Liv Yara Elin Hilma
Chantal Nathalie Vanessa Natasha Kimberley Danielle Manon Annelies Marjolein Ellen Carla Brigitte Rianne Mirjam Aylin Selin
Fatima Aisha Leila Samira Yasmine Zeynep Elif Meryem Amina Hanan Dilara Katarzyna Agnieszka Magdalena Ewa Anja Birgit Ute
Heike Claudia Sabine Agathe Liliana Fabienne Isabelle Camille Chloe Priya Anita Sunita Asha Lakshmi Amara Nadia Layla Rana
Sarah Rachel Laura Jessica Emily Hannah Charlotte Olivia Grace Alice""".split()
SURNAMES = """Jansen Janssen Bakker Visser Smit Meijer Meyer Bos Mulder Vos Peters Hendriks Dekker Dijkstra Brouwer Kok Jacobs
Vermeulen Willems Kuipers Postma Hoekstra Prins Koster Huisman Hermans Kramer Maas Verhoeven Wolters Scholten Veenstra Schouten
Timmermans Gerritsen Hofman Bosman Evers Lambrecht Zwart Blom Koning Kuiper Kaiser Wagenaar Jonker Haan Peeters Hartman Dijk
Bouwman Brandt Roelofs Wijnands Koopman Kleijn Hoogland Smeets Geurts Klaassen Boer Verbeek Pool Rijnders Groen Sluis Bruin
Verbruggen Dorrestein Aalbers Remmers Slot Tuinman Veldhuis Overbeek Haverkamp Stam Doornbos Krol Winkel Eijkelboom Nijland
Bergsma Folkers Seinen Hakvoort Otten Sikkema Terpstra Kooistra Wiersma Zijlstra Zandvliet Bijl Ouwehand Rietveld Hogeveen
Loman Dubbeld Knoop Ligthart Heuvel Mol Moerman Steenbergen Appelman Schut Roest Jongkind Baas Kroon Oudshoorn Wester
Nieuwenhuis Pothoven Rademaker Sprenger Tromp Wolff Zomer Aarts Bongers Cramer Dammers Esselink Fokkema Gosens Hulshof
Idzinga Kamphuis Lensink Mellema Nagel Oosterhuis Pouwels Quist Reuvers Stegeman Tolsma Uiterwijk Visscher Wassink Yntema
Zondervan Abdi Yilmaz Demir Kaya Celik Kaplan Ozturk Aydin Arslan Dogan Amrani Bouzid Haddad Benali Mansouri Idrissi Hamdi
Kowalski Nowak Wisniewski Wojcik Kaminski Lewandowski Zielinski Szymanski Schneider Schmidt Fischer Weber Wagner Becker
Hoffmann Schulz Koch Richter Klein Wolf Neumann Schwarz Krause Braun Hartmann Lange Lehmann Keller Fuchs Vogel Roth Ritter
Dupont Moreau Laurent Lefevre Garnier Mercier Fontaine Rousseau Smith Taylor Brown Wilson Evans Walker Hughes Edwards Green
Singh Sharma Kumar Patel Gupta Sewdien Ramdin Bhagwandin Sookdeo Mohan Pinas Wijdenbosch Linger Hasselbaink Jansz Tahapary
Latumahina Pattiasina Wattimena Sahetapy Nanlohy Hukom Souisa Aisha Warsame Hussein Mohamud Osman Ahmed Tesfay Haile Berhe""".split()
TUSSEN = [("", 0.7599), ("De", 0.147), ("Van", 0.050), ("Van Der", 0.035), ("Van Den", 0.008), ("v.", 0.0016),
          ("v/d", 0.0013), ("Ten", 0.0008), ("Den", 0.0004), ("Van De", 0.0003), ("Ter", 0.0002)]
PLACES = """Aalsmeer Aalten Abcoude Alkmaar Almelo Almere Alphen Amersfoort Amstelveen Apeldoorn Appingedam Arnemuiden Arnhem
Assen Baarle Baarn Barneveld Beilen Bellingwolde Bemmel Bergen Bergeijk Best Beverwijk Bilthoven Bladel Blokzijl Bodegraven
Boskoop Boxtel Breda Brielle Bunnik Bunschoten Cadzand Cuijk Culemborg Dalfsen Delden Delfzijl Delft Denekamp Deventer
Didam Dinxperlo Doesburg Doetinchem Dokkum Dordrecht Dreumel Drunen Duiven Edam Ede Eemnes Eersel Eibergen Eindhoven Elburg
Emmeloord Emmen Enkhuizen Enschede Epe Ermelo Etten Geertruidenberg Geldermalsen Geldrop Gennep Giessenburg Goes Gorinchem
Gouda Grave Groenlo Groningen Gulpen Haaksbergen Haarlem Harderwijk Hardenberg Harlingen Hattem Heemskerk Heemstede Heerde
Heerenveen Heerhugowaard Heerlen Heino Helmond Hengelo Hilversum Hoogeveen Hoogezand Hoorn Hulst Ijmuiden Ijsselstein Joure
Kampen Katwijk Kerkrade Kesteren Klazienaveen Kloosterzande Koedijk Kollum Krimpen Laren Leek Leerdam Leiden Lelystad Lemmer
Lichtenvoorde Lisse Lochem Loon Maarssen Maassluis Maastricht Makkum Meppel Middelburg Middelharnis Mijdrecht Naaldwijk Naarden
Nijkerk Nijmegen Nuenen Nunspeet Oirschot Oisterwijk Oldenzaal Oosterhout Oss Ottersum Oudewater Panningen Papendrecht Purmerend
Putten Raalte Reeuwijk Rhenen Ridderkerk Roermond Roosendaal Rosmalen Rotterdam Ruinen Schagen Schiedam Schoonhoven Sittard
Sliedrecht Sneek Soest Spijkenisse Stadskanaal Steenwijk Tegelen Terneuzen Tiel Tilburg Uden Uithoorn Urk Utrecht Vaals
Valkenburg Veenendaal Veghel Veldhoven Venlo Venray Vianen Vlaardingen Vlissingen Voorburg Voorschoten Vught Waalwijk Wageningen
Warffum Weert Weesp Wijchen Winschoten Winterswijk Woerden Wormer Zaandam Zaltbommel Zeist Zevenaar Zierikzee Zoetermeer
Zundert Zutphen Zwanenburg Zwijndrecht Zwolle Anjum Bedum Beets Blije Boazum Buitenpost Dronryp Eexta Franeker Grou Hallum
Hindeloopen Idaard Jirnsum Kimswerd Loenga Marrum Nes Oentsjerk Pingjum Raerd Roordahuizum Stiens Tzum Uitwellingerga Wirdum
Workum Ysbrechtum Zwaagwesteinde Bedum Eelde Foxhol Glimmen Haren Kropswolde Leens Midwolda Noordlaren Onnen Pieterburen
Rottum Sauwerd Tolbert Usquert Vries Wehe Zuidhorn Aduard Aalst Berlicum Chaam Dongen Esbeek Gilze Haps Heeze Hooge Kaatsheuvel
Liessel Mierlo Nederwetten Ommel Putte Reusel Rijsbergen Sprang Teteringen Udenhout Vessem Wanroij Zeeland Arcen Bocholtz
Brunssum Eijsden Geleen Heythuysen Itteren Jabeek Kessel Limbricht Meerssen Noorbeek Obbicht Posterholt Roosteren Schinnen
Thorn Ulestraten Venlo Waubach Zonhoven Bathmen Colmschate Diepenveen Epse Gorssel Harfsen Joppe Laag Markelo Okkenbroek
Raalte Terwolde Vorden Wilp Zwolle Beusichem Culemborg Driel Echteld Gameren Haaften Ingen Kerk Lienden Maurik Neerijnen
Opheusden Rijswijk Tricht Varik Zoelen Abbenes Badhoevedorp Cruquius Dinteloord Ecq Friesche Gaag Hillegom Isselburg Julianadorp
Kudelstaart Lijnden Muiderberg Nieuwveen Oegstgeest Piershil Rijsenhout Sassenheim Teylingen Uitgeest Vinkeveen Wassenaar""".split()
PLACE_PREFIX = ["Oud", "Nieuw", "Noord", "Zuid", "Oost", "West", "Groot", "Klein", "Sint", "Hoog", "Laag"]
PLACE_SUFFIX = ["dorp", "hout", "veen", "kerk", "wolde", "zijl", "broek", "hoek", "wijk", "dam", "donk", "gem", "heide", "meer"]
PLACE_AAN = ["Aan De Maas", "Aan Den Rijn", "Aan De Vecht", "Aan De Amstel", "Aan De Zaan", "Aan Den Ijssel", "Aan Zee",
             "Aan De Lek", "Aan De Waal", "Aan De Dinkel"]
STREET_BASE = """Kerk Molen Dorp School Beuk Eik Linde Berk Els Iep Den Spar Wilg Populier Kastanje Noten Appel Peren Kersen Roos
Tulp Lelie Zonne Maan Ster Wind Water Bos Heide Duin Strand Haven Brug Kade Markt Plein Station Fabriek Spoor Kanaal Sluis
Polder Dijk Weide Akker Hof Tuin Park Veld Beek Rivier Meer Vijver Gracht Singel Burg Raad Pastoor Kapelaan Dokter Notaris
Burgemeester Koning Prins Prinses Koningin Willem Juliana Beatrix Emma Wilhelmina Oranje Nassau Bernhard Hendrik Frederik""".split()
STREET_SUF = ["straat", "laan", "weg", "dijk", "plein", "kade", "pad", "hof", "singel", "steeg", "gracht", "baan", "dreef", "erf", "park"]
STREET_NAMES = ["Rembrandt", "Vermeer", "Mondriaan", "Van Gogh", "Erasmus", "Spinoza", "Huygens", "De Ruyter", "Tromp", "Piet Hein",
                "Bilderdijk", "Multatuli", "Vondel", "Cruquius", "Leeghwater", "Boerhaave", "Mozart", "Beethoven", "Chopin",
                "Bach", "Brahms", "Schubert", "Verdi", "Newton", "Einstein", "Darwin", "Pasteur", "Curie", "Galilei", "Kepler"]
HN_SUFFIX = [("", 0.329), ("bis", 0.115), ("2", 0.114), ("B", 0.114), ("A", 0.112), ("huis", 0.108), ("1", 0.108)]
COUNTRIES = ["Duitsland", "Indonesië", "Polen", "België", "Eritrea", "Somalië", "Marokko", "Turkije", "Frankrijk",
             "Groot-Brittannië", "Irak", "Syrië", "Afghanistan", "Suriname"]
NAT_SOLE = [("Syrië", 1302), ("Afghanistan", 1245), ("Duitsland", 1076), ("Marokko", 390), ("Turkije", 334)]
NAT_DUAL = [("Syrië", 1100), ("Duitsland", 1092), ("Afghanistan", 1027), ("Indonesië", 374), ("Turkije", 356),
            ("Suriname", 341), ("Marokko", 306)]
TITLES = ["Verblijfsvergunning regulier bepaalde tijd", "Verblijfsvergunning asiel bepaalde tijd",
          "Verblijfsvergunning regulier onbepaalde tijd"]
# own paraphrase wordings for the query side (the bench rewords every non-EU title; not the bench strings)
TITLE_PARA = {
    TITLES[0]: ["Regular residence permit, limited duration", "residence permit (regular) for a fixed term", "Tijdelijke reguliere verblijfsvergunning",
                "Regulier verblijf voor bepaalde duur", "fixed-term regular residence permit", "Verblijfstitel regulier, tijdelijk",
                "Reguliere verblijfsvergunning met een einddatum", "Time-limited regular residency permit"],
    TITLES[1]: ["Asylum residence permit for a fixed period", "Tijdelijke asielvergunning", "Asielverblijfsvergunning, bepaalde duur",
                "asylum permit, limited term", "Verblijfsvergunning voor asiel (tijdelijk)", "Temporary asylum residence permit",
                "Vergunning asiel voor een beperkte periode", "Fixed-term asylum residency"],
    TITLES[2]: ["Permanent regular residence permit", "Reguliere verblijfsvergunning zonder einddatum", "Regular residence permit, unlimited duration",
                "Onbepaalde-tijd verblijfsvergunning (regulier)", "indefinite regular residency permit", "Verblijfstitel regulier, permanent",
                "Verblijfsvergunning regulier voor onbepaalde duur", "regular residence permit with no expiry"],
}
WRAP = ["The {k} is {v}.", "The {k} on this record reads {v}.", "{v} (the {k} for this person)", "the {k} given is {v}",
        "According to the file, the {k} is {v}."]
WRAP_KEYS = {"geboorteplaats": "birthplace", "woonplaats": "town of residence", "straatnaam": "street name", "achternaam": "surname"}


def wchoice(rng, pairs):
    return rng.choices([p[0] for p in pairs], weights=[p[1] for p in pairs])[0]


# Zipf-ish surname / first-name popularity so the shared-name rate of random pairs is ~1% like the bench
def zipf(items, s):
    return items, [1 / (i + 1) ** s for i in range(len(items))]


SUR_POP = zipf(SURNAMES, 0.45)
FM_POP, FF_POP = zipf(FIRST_M, 0.6), zipf(FIRST_F, 0.6)
PLACE_CACHE: list = []


def place(rng):
    r = rng.random()
    b = rng.choice(PLACES)
    if r < 0.55:
        return b
    if r < 0.75:
        return f"{rng.choice(PLACE_PREFIX)} {b}" if rng.random() < 0.5 else f"{rng.choice(PLACE_PREFIX)}{b.lower()}"
    if r < 0.88:
        return b + rng.choice(PLACE_SUFFIX)[0:0] + f" {rng.choice(PLACE_AAN)}"
    return f"{b}{rng.choice(PLACE_SUFFIX)}"


def street(rng):
    r = rng.random()
    suf = rng.choice(STREET_SUF)
    if r < 0.6:
        return rng.choice(STREET_BASE) + suf
    if r < 0.8:
        return f"{rng.choice(STREET_NAMES)}{suf}"
    if r < 0.9:
        return f"{rng.choice(['De', 'Het', 'Van'])} {rng.choice(STREET_BASE)}{suf}".replace("Van ", "Van ")
    return f"{rng.choice(STREET_BASE)} {rng.choice(['Hendrik', 'Willem', 'Johan', 'Anna', 'Maria'])}{suf}"


def address(rng):
    hn = str(rng.randint(1, 250))
    sfx = wchoice(rng, HN_SUFFIX)
    return {"straatnaam": street(rng), "huisnummer": f"{hn} {sfx}".strip(),
            "postcode": f"{rng.randint(1000, 9999)}{rng.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ')}{rng.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ')}",
            "woonplaats": place(rng)}


def rid(rng):
    return f"{rng.randrange(10 ** 9):09d}"


def dob(rng):
    d = datetime.date(1945, 1, 1) + datetime.timedelta(days=rng.randrange(365 * 65))
    return d.isoformat()


def person(rng):
    sex = rng.choice("MV")
    pool = FM_POP if sex == "M" else FF_POP
    first = rng.choices(*pool)[0]
    r = rng.random()
    if r < 0.142:
        first = f"{first} {rng.choices(*(FM_POP if rng.random() < 0.5 else FF_POP))[0]}"
    if rng.random() < 0.06:
        first = "".join(f"{w[0]}." for w in first.split())
    foreign = rng.random() > 0.728
    land = rng.choice(COUNTRIES) if foreign else "Nederland"
    if not foreign:
        nat = "Nederland"
    else:
        r = rng.random()
        nat = "Nederland" if r < 0.064 else (f"Nederland/{wchoice(rng, NAT_DUAL)}" if r < 0.545 else wchoice(rng, NAT_SOLE))
    eu = nat.startswith("Nederland") or rng.random() < 0.235
    p = {"achternaam": rng.choices(*SUR_POP)[0], "geboortedatum": dob(rng), "geboorteland": land,
         "geboorteplaats": place(rng), "geslacht": sex, "nationaliteit": nat,
         "tussenvoegsel": wchoice(rng, TUSSEN), "verblijfstitel": "EU-burger" if eu else rng.choice(TITLES),
         "voornamen": first, "record_id": rid(rng), **address(rng)}
    return {k: p[k] for k in sorted(p)}


# ------------------------------------------------------------------ perturbations (query -> gold)
def typo(rng, s):
    s0 = s
    for _ in range(8):
        i = rng.randrange(len(s))
        op = rng.choice(["dbl", "undbl", "del", "swap", "vow", "ei", "ij"])
        if op == "dbl" and s[i].isalpha():
            s = s[:i] + s[i] + s[i:]
        elif op == "undbl" and i + 1 < len(s) and s[i] == s[i + 1]:
            s = s[:i] + s[i + 1:]
        elif op == "del" and len(s) > 3:
            s = s[:i] + s[i + 1:]
        elif op == "swap" and i + 1 < len(s):
            s = s[:i] + s[i + 1] + s[i] + s[i + 2:]
        elif op == "vow" and s[i].lower() in "aeiou":
            s = s[:i] + rng.choice("aeiou".replace(s[i].lower(), "")) + s[i + 1:]
        elif op == "ei":
            s = s.replace("ei", "ai", 1) if "ei" in s else s.replace("ai", "ei", 1) if "ai" in s else s
        elif op == "ij":
            s = s.replace("ij", "ei", 1) if "ij" in s else s.replace("ei", "ij", 1) if "ei" in s else s
        if s != s0:
            return s[0].upper() + s[1:]
    return s0 + s0[-1]


def shift_dob(rng, d):
    y, m, dd = int(d[:4]), int(d[5:7]), int(d[8:])
    r = rng.random()
    date = datetime.date(y, m, dd)
    if r < 0.62:                                           # +-1..3 days
        return (date + datetime.timedelta(days=rng.choice([-1, 1]) * rng.choices([1, 2, 3], [0.7, 0.28, 0.02])[0])).isoformat()
    if r < 0.87:                                           # year +-1 / +-2, same month-day
        try:
            return date.replace(year=y + rng.choice([-1, 1]) * rng.choices([1, 2], [0.85, 0.15])[0]).isoformat()
        except ValueError:
            return date.replace(year=y + 1, day=28).isoformat()
    if r < 0.96:                                           # YYYY-DD-MM swap (invalid month allowed, like the bench)
        yy = y + (rng.choice([-1, 1]) if rng.random() < 0.15 else 0)
        return f"{yy:04d}-{dd:02d}-{m:02d}"
    return (date + datetime.timedelta(days=rng.choice([-1, 1]) * rng.randint(4, 400))).isoformat()


def perturb_first(rng, v):
    if rng.random() < 0.25 and len(v) > 3 and "." not in v:
        return typo(rng, v)
    if "." in v:                                           # initial -> a full name
        pool = FIRST_M + FIRST_F
        cand = [n for n in pool if n[0] == v[0]]
        return rng.choice(cand) if cand else v
    return "".join(f"{w[0]}." for w in v.split())


TV_ALIAS = {"Van Der": "v/d", "Van": "v.", "Van Den": "v/d"}


def perturb_tv(rng, v):
    if v == "":
        return rng.choice(["De", "Van", "De", "Van Der"])
    if v in TV_ALIAS and rng.random() < 0.5:
        return TV_ALIAS[v]
    if v in ("v.", "v/d"):
        return {"v.": "Van", "v/d": "Van Der"}[v]
    return ""


def make_pair(rng):
    """-> (query_clean, gold, applied) where gold is the same person; the query side may carry the changed fields."""
    base = person(rng)
    q, g = dict(base), dict(base)
    q["record_id"], g["record_id"] = rid(rng), rid(rng)
    applied = []

    def side():
        return (q, g) if rng.random() < 0.5 else (g, q)

    if rng.random() < 0.614:
        g.update(address(rng))
        applied.append("address")
    if rng.random() < 0.526:
        a, b = side()
        b["geboortedatum"] = shift_dob(rng, a["geboortedatum"])
        applied.append("dob")
    if rng.random() < 0.198:
        a, b = side()
        b["voornamen"] = perturb_first(rng, a["voornamen"])
        applied.append("voornamen")
    if rng.random() < 0.04:
        a, b = side()
        b["achternaam"] = typo(rng, a["achternaam"])
        applied.append("achternaam")
    if rng.random() < 0.031:
        a, b = side()
        b["tussenvoegsel"] = perturb_tv(rng, a["tussenvoegsel"])
        applied.append("tussenvoegsel")
    if rng.random() < 0.007:                               # not in the bench: surname/first-name swap, kept rare
        a, b = side()
        b["achternaam"], b["voornamen"] = a["voornamen"].rstrip("."), a["achternaam"]
        applied.append("name_swap")
    return q, g, applied


def para_noise(rng, q):
    """Query-only reword like the bench: non-EU title always, ~2% of rows one text field wrapped in a sentence."""
    q = dict(q)
    if q["verblijfstitel"] != "EU-burger":
        q["verblijfstitel"] = rng.choice(TITLE_PARA[q["verblijfstitel"]])
    if rng.random() < 0.02:
        k = rng.choice(list(WRAP_KEYS))
        q[k] = rng.choice(WRAP).format(k=WRAP_KEYS[k], v=q[k])
    return q


# ------------------------------------------------------------------ hard negatives & distractors
def valid_dob(*cands):
    for x in cands:
        try:
            return datetime.date.fromisoformat(x)
        except ValueError:
            pass
    return datetime.date(1980, 1, 1)


def hard_negative(rng, q, g, kind):
    n = person(rng)
    if kind == "namesake":      # same name, other person: different birthplace and birth date
        n.update({k: q[k] for k in ("achternaam", "tussenvoegsel", "voornamen", "geslacht")})
        d = valid_dob(q["geboortedatum"], g["geboortedatum"])
        n["geboortedatum"] = (d + datetime.timedelta(days=rng.choice([-1, 1]) * rng.randint(90, 2000))).isoformat()
    elif kind == "sibling":     # same surname and household address, other first name / birth date
        n.update({k: q[k] for k in ("achternaam", "tussenvoegsel", "straatnaam", "huisnummer", "postcode", "woonplaats")})
        n["geboorteland"], n["nationaliteit"], n["verblijfstitel"] = q["geboorteland"], q["nationaliteit"], q["verblijfstitel"]
        d = valid_dob(g["geboortedatum"], q["geboortedatum"])
        n["geboortedatum"] = (d + datetime.timedelta(days=rng.choice([-1, 1]) * rng.randint(400, 5000))).isoformat()
        if n["voornamen"] == g["voornamen"]:
            n["voornamen"] = rng.choice(FIRST_M if n["geslacht"] == "M" else FIRST_F)
    else:                       # lookalike: same birthplace, sex, birth date (+-1 day), different names
        n.update({k: g[k] for k in ("geboorteplaats", "geslacht", "geboorteland")})
        d = valid_dob(g["geboortedatum"], q["geboortedatum"])
        n["geboortedatum"] = (d + datetime.timedelta(days=rng.choice([-1, 0, 1]))).isoformat()
    n["record_id"] = rid(rng)
    return {k: n[k] for k in sorted(n)}


def sim_first(a, b):
    a, b = a.rstrip("."), b.rstrip(".")
    return a == b or a.replace(".", "")[:1] == b.replace(".", "")[:1] and ("." in a or "." in b)


def dob_close(a, b):
    try:
        d = abs((datetime.date.fromisoformat(a) - datetime.date.fromisoformat(b)).days)
    except ValueError:
        return a[0:4] == b[0:4] or a[:4] == b[:4]
    return d <= 3 or (a[5:] == b[5:] and abs(int(a[:4]) - int(b[:4])) <= 2)


def oracle(q, d):
    """Rule-based matcher used to guarantee the gold stays the unique best candidate."""
    s = 0
    s += 2 * (q["achternaam"] == d["achternaam"] or q["achternaam"][:3] == d["achternaam"][:3])
    s += 2 * (q["voornamen"] == d["voornamen"] or sim_first(q["voornamen"], d["voornamen"]))
    s += 3 * dob_close(q["geboortedatum"], d["geboortedatum"])
    s += 3 * (q["geboorteplaats"] == d["geboorteplaats"])
    s += q["geslacht"] == d["geslacht"]
    s += q["geboorteland"] == d["geboorteland"]
    s += q["nationaliteit"] == d["nationaliteit"]
    return s


def build_row(rng, n_cand, hn):
    q, g, applied = make_pair(rng)
    if "name_swap" in applied and n_cand == 2:
        pass
    n_hn = 0
    if hn and n_cand >= 2:
        n_hn = 1 if n_cand < 8 else rng.randint(1, 3)
    taken = {q["record_id"], g["record_id"]}
    dis, kinds = [], []
    qshare = (q["geboorteplaats"], g["geboorteplaats"], q["woonplaats"], g["woonplaats"])
    for i in range(n_cand - 1):
        if i < n_hn:
            kind = rng.choice(["namesake", "sibling", "lookalike"])
            for _ in range(20):
                d = hard_negative(rng, q, g, kind)
                if oracle(q, d) < oracle(q, g):
                    break
            else:
                return None
            kinds.append(kind)
        else:
            for _ in range(50):
                d = person(rng)
                if (d["geboorteplaats"] in qshare or d["woonplaats"] in qshare or d["geboortedatum"] == q["geboortedatum"]
                        or d["geboortedatum"] == g["geboortedatum"]):
                    continue
                break
            else:
                return None
        if d["record_id"] in taken:
            d["record_id"] = rid(rng)
        taken.add(d["record_id"])
        dis.append(d)
    if any(oracle(q, d) >= oracle(q, g) for d in dis):
        return None
    return q, g, dis, kinds, applied


def desc(rec):
    return json.dumps(rec, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def cand(rec):
    return {"id": f"entity-{rec['record_id']}", "label": f"Entity {rec['record_id']}", "description": desc(rec), "ordinal_value": None}


# ------------------------------------------------------------------ baselines (also used on the bench)
def base_exact_name(rng, q, recs):
    key = lambda r: (r["voornamen"], r["tussenvoegsel"], r["achternaam"])
    m = [i for i, r in enumerate(recs) if key(r) == key(q)]
    return rng.choice(m) if m else rng.randrange(len(recs))


def base_field_votes(rng, q, recs):
    sc = [sum(r[k] == q[k] for k in FIELDS if k != "record_id") for r in recs]
    best = max(sc)
    return rng.choice([i for i, s in enumerate(sc) if s == best])


def base_birthplace(rng, q, recs):
    m = [i for i, r in enumerate(recs) if r["geboorteplaats"] == q["geboorteplaats"]]
    return rng.choice(m) if m else rng.randrange(len(recs))


BASELINES = {"exact_name": base_exact_name, "field_votes": base_field_votes, "birthplace": base_birthplace}


def score_baselines(rows, seed=0):
    """rows: iterable of (stratum, tag, query_dict, [cand dicts], gold_index). -> accuracy dict by stratum / tag."""
    rng = random.Random(seed)
    acc = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for stratum, tag, q, recs, gi in rows:
        for name, fn in BASELINES.items():
            ok = fn(rng, q, recs) == gi
            for key in ("all", f"n={stratum}", f"tag={tag}"):
                a = acc[name][key]
                a[0] += ok
                a[1] += 1
    return {n: {k: round(v[0] / v[1], 4) for k, v in sorted(d.items())} for n, d in acc.items()}


# ------------------------------------------------------------------ main
def main():
    df = c.bench_df()
    sub = c.bench_task(df, "canonical_entity")
    brow = sub.iloc[0].to_dict()
    pool = c.instr_pool(sub)
    bench_rids = set()
    bench_keys = set()
    bench_rows = []
    for r in sub.itertuples():
        qd = json.loads(r.state_json)["query_record"]
        recs = [json.loads(cd["description"]) for cd in json.loads(r.candidates_json)]
        ids = [cd["id"] for cd in json.loads(r.candidates_json)]
        gi = ids.index(r.gold_candidate_id)
        bench_rows.append((r.candidate_count, "bench", qd, recs, gi))
        for d in recs + [qd]:
            bench_rids.add(d["record_id"])
            bench_keys.add((d["voornamen"], d["achternaam"], d["geboortedatum"], d["geboorteplaats"]))
    # format self-check: our description encoder reproduces the bench byte-for-byte
    for r in sub.head(20).itertuples():
        for cd in json.loads(r.candidates_json):
            assert desc(json.loads(cd["description"])) == cd["description"]

    raw = []                 # (rec dict, aux)
    for n in STRATA:
        for i in range(PER_STRATUM):
            rng = c.rng_for(SLUG, n, i)
            hn = rng.random() < HN_RATE
            out = None
            while out is None:
                out = build_row(rng, n, hn)
            q, g, dis, kinds, applied = out
            rids = {q["record_id"], g["record_id"], *[d["record_id"] for d in dis]}
            if rids & bench_rids:
                continue
            if (q["voornamen"], q["achternaam"], q["geboortedatum"], q["geboorteplaats"]) in bench_keys:
                continue
            qn = para_noise(rng, q)
            cands = [cand(g)] + [cand(d) for d in dis]
            tag = "hn" if kinds else "plain"
            rid_ = f"synth-entity-{'hn-' if kinds else ''}{n:03d}-{i:05d}"
            rec = c.make_row(brow, row_id=rid_, instruction=c.pick(rng, pool), state={"query_record": qn}, cands=cands,
                             gold_id=f"entity-{g['record_id']}", repo="synthetic/canonical_entity", rng=rng)
            raw.append((rec, (n, tag, q, g, dis, applied, kinds)))
    c.rng_for(SLUG, "shuffle").shuffle(raw)

    idx = c.heldout_index()
    kept, removed = [], collections.Counter()
    seen = set()
    for rec, aux in raw:
        d = idx.is_dup(rec["state"])
        if d:
            removed[d] += 1
        elif rec["state"] in seen:
            removed["intra"] += 1
        else:
            seen.add(rec["state"])
            kept.append((rec, aux))
    by = collections.defaultdict(list)
    for rec, aux in kept:
        by[aux[0]].append((rec, aux))
    total = N_TRAIN + N_VAL
    per = total // len(STRATA)
    sel = []
    for n in STRATA:
        sel += by[n][: per + (1 if n in STRATA[: total - per * len(STRATA)] else 0)]
    c.rng_for(SLUG, "final").shuffle(sel)
    val, train = sel[:N_VAL], sel[N_VAL:N_VAL + N_TRAIN]

    d = c.OUT / SLUG
    d.mkdir(parents=True, exist_ok=True)
    for name, rs in (("train", train), ("val", val)):
        with open(d / f"{name}.jsonl", "w") as f:
            for rec, _ in rs:
                c.v2.check(rec)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # diagnostics
    chars = collections.defaultdict(list)
    for rec, aux in train + val:
        chars[aux[0]].append(len(rec["state"]) + sum(len(k) + len(v) for k, v in next(iter(rec["questions"].values()))["criteria"].items()))
    diffs = collections.Counter(len(set(aux[5]) - {"name_swap"}) for _, aux in train)
    ap = collections.Counter(a for _, aux in train for a in aux[5])
    pm = [(aux[0], aux[1], aux[2], [aux[3]] + aux[4], 0) for _, aux in train + val]
    syn = score_baselines(pm)
    bn = score_baselines(bench_rows)
    rep = {"task": brow["task_id"], "upstream": "none (synthetic, generated by converters/v3/synth_canonical_entity.py)",
           "licence": "ours (synthetic)", "rows_train": len(train), "rows_val": len(val),
           "candidates_before_dedupe": len(raw), "removed_vs_heldout": dict(removed),
           "strata_counts_train": dict(collections.Counter(a[0] for _, a in train)),
           "hard_negative_rows_train": sum(1 for _, a in train if a[1] == "hn"),
           "applied_perturbation_rates_train": {k: round(v / len(train), 4) for k, v in ap.items()},
           "n_changed_field_groups_hist_train": dict(sorted(diffs.items())),
           "mean_chars_per_stratum": {n: round(sum(v) / len(v)) for n, v in sorted(chars.items())},
           "baseline_accuracy_synthetic": syn, "baseline_accuracy_bench_2222": bn, "seed": c.SEED}
    (d / "build_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({k: rep[k] for k in ("rows_train", "rows_val", "removed_vs_heldout", "hard_negative_rows_train",
                                        "applied_perturbation_rates_train")}, ensure_ascii=False))
    for nme in BASELINES:
        print(nme, "synthetic all", syn[nme]["all"], "plain", syn[nme].get("tag=plain"), "hn", syn[nme].get("tag=hn"),
              "| bench all", bn[nme]["all"])


if __name__ == "__main__":
    main()
