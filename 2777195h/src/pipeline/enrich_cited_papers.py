"""Enrich cited papers with metadata from Semantic Scholar batch API."""

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import requests


# S2 Batch Client

S2_BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
S2_SINGLE_URL = "https://api.semanticscholar.org/graph/v1/paper"

# Fields we need for the planned analyses
S2_FIELDS = ",".join([
    "paperId",
    "title",
    "year",
    "venue",
    "publicationVenue",       # structured venue with type (journal/conference)
    "publicationTypes",       # e.g. ["JournalArticle", "Conference"]
    "fieldsOfStudy",          # e.g. ["Computer Science", "Mathematics"]
    "s2FieldsOfStudy",        # more granular, with source info
    "authors.name",           # must request sub-fields explicitly
    "authors.affiliations",
    "citationCount",
    "influentialCitationCount",
    "openAccessPdf",
    "externalIds",
])


class S2BatchClient:
    def __init__(self, api_key: str, rate_limit: float = 1.0):
        self.session = requests.Session()
        if api_key:
            self.session.headers["x-api-key"] = api_key
        self.rate_limit = rate_limit
        self._last_request = 0.0
        self.requests_made = 0
        self.total_papers_fetched = 0

    def _wait(self):
        elapsed = time.time() - self._last_request
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)
        self._last_request = time.time()
        self.requests_made += 1

    def fetch_batch(self, paper_ids: list[str], max_retries: int = 3) -> list[dict | None]:
        assert len(paper_ids) <= 500, f"Batch size {len(paper_ids)} exceeds 500"

        for attempt in range(max_retries):
            self._wait()
            try:
                resp = self.session.post(
                    S2_BATCH_URL,
                    params={"fields": S2_FIELDS},
                    json={"ids": paper_ids},
                    timeout=60,
                )
                if resp.status_code == 429:
                    wait = min(60 * (2 ** attempt), 300)
                    print(f"  Rate limited, waiting {wait}s (attempt {attempt+1})...")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                results = resp.json()
                self.total_papers_fetched += sum(1 for r in results if r is not None)
                return results
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    wait = 10 * (attempt + 1)
                    print(f"  Request error: {e}, retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  FAILED after {max_retries} attempts: {e}")
                    return [None] * len(paper_ids)
        return [None] * len(paper_ids)


REGION_LABELS = [
    "East Asian",         # Chinese, Japanese, Korean
    "South Asian",        # Indian subcontinent
    "Southeast Asian",    # Vietnamese, Thai, Filipino, Indonesian, Malay
    "Middle Eastern",     # Arabic, Persian, Turkish, Hebrew
    "African",            # Sub-Saharan African names
    "Hispanic/Latino",    # Spanish, Portuguese origin
    "Eastern European",   # Slavic, Baltic, Hungarian, Romanian
    "Western European",   # Germanic, Romance (non-Hispanic), Nordic, Celtic
    "Anglo-Saxon",        # English-origin names
    "Unknown",
]

# Maps keywords in S2 affiliation strings to regions.
AFFILIATION_COUNTRY_MAP = {
    # East Asian
    "tsinghua": "East Asian", "peking university": "East Asian",
    "beihang": "East Asian", "zhejiang": "East Asian",
    "fudan": "East Asian", "shanghai": "East Asian",
    "nanjing": "East Asian", "harbin": "East Asian",
    "chinese academy": "East Asian", "huazhong": "East Asian",
    "wuhan": "East Asian", "sun yat-sen": "East Asian",
    "xiamen": "East Asian", "sichuan": "East Asian",
    "beijing": "East Asian", "china": "East Asian",
    "chinese university": "East Asian", "hong kong": "East Asian",
    "hkust": "East Asian", "cuhk": "East Asian",
    "seoul national": "East Asian", "kaist": "East Asian",
    "korea": "East Asian", "samsung": "East Asian",
    "naver": "East Asian", "kakao": "East Asian",
    "university of tokyo": "East Asian", "kyoto": "East Asian",
    "riken": "East Asian", "ntt": "East Asian",
    "keio": "East Asian", "waseda": "East Asian",
    "national taiwan": "East Asian", "academia sinica": "East Asian",
    "tencent": "East Asian", "alibaba": "East Asian",
    "baidu": "East Asian", "huawei": "East Asian",
    "bytedance": "East Asian", "megvii": "East Asian",
    "sensetime": "East Asian", "nwpu": "East Asian",
    "ustc": "East Asian", "sjtu": "East Asian",
    "xidian": "East Asian", "buaa": "East Asian",
    # Extra Western European affiliations
    "tum": "Western European", "tu munich": "Western European",
    "tu darmstadt": "Western European", "kit": "Western European",
    "fraunhofer": "Western European", "dfki": "Western European",
    "tu wien": "Western European", "tu graz": "Western European",
    "ku leuven": "Western European", "ghent": "Western European",
    "tu delft": "Western European", "utrecht": "Western European",
    "umea": "Western European", "chalmers": "Western European",
    "dtu": "Western European",
    # South Asian
    "iit": "South Asian", "iisc": "South Asian",
    "indian institute": "South Asian", "tata": "South Asian",
    "india": "South Asian", "iiit": "South Asian",
    "pakistan": "South Asian", "lums": "South Asian",
    "bangladesh": "South Asian", "sri lanka": "South Asian",
    # Middle Eastern
    "tel aviv": "Middle Eastern", "technion": "Middle Eastern",
    "hebrew university": "Middle Eastern", "weizmann": "Middle Eastern",
    "israel": "Middle Eastern", "tehran": "Middle Eastern",
    "iran": "Middle Eastern", "sharif": "Middle Eastern",
    "king abdulaziz": "Middle Eastern", "kaust": "Middle Eastern",
    "saudi": "Middle Eastern", "turkey": "Middle Eastern",
    "bilkent": "Middle Eastern", "bogazici": "Middle Eastern",
    "cairo": "Middle Eastern", "egypt": "Middle Eastern",
    # Hispanic/Latino
    "unam": "Hispanic/Latino", "mexico": "Hispanic/Latino",
    "sao paulo": "Hispanic/Latino", "unicamp": "Hispanic/Latino",
    "brazil": "Hispanic/Latino", "chile": "Hispanic/Latino",
    "argentina": "Hispanic/Latino", "colombia": "Hispanic/Latino",
    "barcelona": "Hispanic/Latino", "madrid": "Hispanic/Latino",
    "spain": "Hispanic/Latino", "portugal": "Hispanic/Latino",
    # Eastern European
    "moscow": "Eastern European", "russia": "Eastern European",
    "skoltech": "Eastern European", "czech": "Eastern European",
    "poland": "Eastern European", "warsaw": "Eastern European",
    "budapest": "Eastern European", "hungary": "Eastern European",
    "romania": "Eastern European", "serbia": "Eastern European",
    "croatia": "Eastern European", "bulgaria": "Eastern European",
    "ukraine": "Eastern European", "yandex": "Eastern European",
    # Western European
    "eth zurich": "Western European", "epfl": "Western European",
    "max planck": "Western European", "germany": "Western European",
    "munich": "Western European", "heidelberg": "Western European",
    "rwth": "Western European", "tu berlin": "Western European",
    "inria": "Western European", "cnrs": "Western European",
    "france": "Western European", "paris": "Western European",
    "sorbonne": "Western European", "polytechnique": "Western European",
    "amsterdam": "Western European", "delft": "Western European",
    "netherlands": "Western European", "leuven": "Western European",
    "belgium": "Western European", "zurich": "Western European",
    "switzerland": "Western European", "sweden": "Western European",
    "denmark": "Western European", "norway": "Western European",
    "finland": "Western European", "aalto": "Western European",
    "italy": "Western European", "sapienza": "Western European",
    "politecnico": "Western European", "austria": "Western European",
    "vienna": "Western European",
    # Anglo-Saxon
    "mit": "Anglo-Saxon", "stanford": "Anglo-Saxon",
    "berkeley": "Anglo-Saxon", "cmu": "Anglo-Saxon",
    "carnegie mellon": "Anglo-Saxon", "harvard": "Anglo-Saxon",
    "princeton": "Anglo-Saxon", "yale": "Anglo-Saxon",
    "columbia": "Anglo-Saxon", "cornell": "Anglo-Saxon",
    "caltech": "Anglo-Saxon", "georgia tech": "Anglo-Saxon",
    "michigan": "Anglo-Saxon", "illinois": "Anglo-Saxon",
    "washington": "Anglo-Saxon", "penn": "Anglo-Saxon",
    "nyu": "Anglo-Saxon", "ucla": "Anglo-Saxon",
    "usc": "Anglo-Saxon", "google": "Anglo-Saxon",
    "meta": "Anglo-Saxon", "facebook": "Anglo-Saxon",
    "microsoft": "Anglo-Saxon", "apple": "Anglo-Saxon",
    "amazon": "Anglo-Saxon", "openai": "Anglo-Saxon",
    "deepmind": "Anglo-Saxon", "allen institute": "Anglo-Saxon",
    "oxford": "Anglo-Saxon", "cambridge": "Anglo-Saxon",
    "ucl": "Anglo-Saxon", "imperial": "Anglo-Saxon",
    "edinburgh": "Anglo-Saxon", "toronto": "Anglo-Saxon",
    "montreal": "Anglo-Saxon", "mcgill": "Anglo-Saxon",
    "mila": "Anglo-Saxon", "waterloo": "Anglo-Saxon",
    "melbourne": "Anglo-Saxon", "sydney": "Anglo-Saxon",
    "australia": "Anglo-Saxon", "uk": "Anglo-Saxon",
    "england": "Anglo-Saxon",
    # Southeast Asian
    "singapore": "Southeast Asian", "nus": "Southeast Asian",
    "nanyang": "Southeast Asian", "ntu singapore": "Southeast Asian",
    "vietnam": "Southeast Asian", "thailand": "Southeast Asian",
    "indonesia": "Southeast Asian", "philippines": "Southeast Asian",
    "malaysia": "Southeast Asian",
}


def infer_region_from_affiliation(affiliations: list[str]) -> tuple[str, float]:
    """Infer region from affiliation string(s). Returns (region, confidence)."""
    for affil in affiliations:
        affil_lower = affil.lower()
        for keyword, region in AFFILIATION_COUNTRY_MAP.items():
            if keyword in affil_lower:
                return region, 0.9  # High confidence — objective signal
    return "Unknown", 0.0


GIVEN_NAME_REGION = {}
for name in [
    # Chinese — common romanized given names
    "wei", "jian", "jun", "lei", "fei", "yong", "hao", "tao", "bo", "gang",
    "jie", "chao", "ming", "xin", "qiang", "dong", "long", "peng", "hai",
    "yan", "ying", "hong", "xiao", "yun", "yu", "hua", "ping", "lin", "jing",
    "zhi", "cheng", "yi", "wen", "liang", "bin", "qing", "shuang", "rui",
    "yue", "kai", "nan", "zhe", "guang", "sheng", "tian", "ze", "hang",
    "zheng", "chang", "xiang", "jiaxin", "yiming", "zhen", "yuxuan",
    "xinyu", "ziwei", "haoran", "yifan", "jiaqi", "minghao", "zhiyuan",
    "xuanyi", "yiwei", "zhiwei", "yinghao", "tianyuan", "xuming",
    "jiaming", "yunfei", "chenyu", "jiawei", "xiaoyu", "zhaoyu",
    "tianyu", "shaofeng", "weihua", "zhiming", "guohua", "jinxing",
    "xiangyu", "yuxiang", "bingbing", "dongming", "wenbin", "junfeng",
    "shengli", "xiaoming", "zhonghua", "guodong", "ruiqi", "yicheng",
    # Korean
    "seung", "hyun", "joon", "kyung", "sung", "jin", "soo",
    "hyung", "young", "dong", "sang", "won", "min", "joong",
    "byung", "kwang", "yong", "dae", "hee", "eun", "ji", "yeon",
    # Japanese
    "takeshi", "hiroshi", "kenji", "yuki", "takashi", "satoshi",
    "kazuki", "ryota", "yuto", "haruki", "daiki", "sho", "ryo",
    "kenta", "naoki", "akira", "masashi", "koji", "toshihiko", "yusuke",
    "makoto", "kenichi", "tadashi", "noboru", "atsushi", "hideki",
    "tomoyuki", "masayuki", "hidetoshi", "shinji", "daisuke",
]:
    GIVEN_NAME_REGION[name] = "East Asian"

# South Asian given names
for name in [
    "arjun", "rahul", "amit", "suresh", "rajesh", "vikram", "deepak",
    "arun", "sanjay", "pradeep", "ashok", "ramesh", "mahesh", "dinesh",
    "sunil", "anand", "vijay", "ravi", "nitin", "ajay", "saurabh",
    "gaurav", "ankur", "varun", "rohit", "sachin", "manish", "vivek",
    "harsh", "karan", "pranav", "chirag", "dhruv", "ishaan", "aditya",
    "priya", "neha", "shreya", "pooja", "divya", "swati", "ankita",
    "nandini", "pallavi", "kavita", "sunita", "meera", "lakshmi",
    "ananya", "kritika", "tanvi", "isha", "richa", "siddharth",
    "abhishek", "anurag", "tushar", "piyush", "himanshu", "neeraj",
]:
    GIVEN_NAME_REGION[name] = "South Asian"

# Middle Eastern given names
for name in [
    "mohammad", "ahmed", "ali", "hussein", "hassan", "omar", "youssef",
    "mustafa", "ibrahim", "khalil", "reza", "amir", "nasser", "fatemeh",
    "zahra", "maryam", "saeed", "hamid", "hossein", "mehdi", "alireza",
    "ehsan", "parham", "sina", "majid", "javad", "arash", "babak",
    "dariush", "farzad", "kamran", "nima", "omid", "payam", "shahram",
    "moshe", "oren", "yoav", "noam", "ido", "eran", "alon", "nadav",
    "tamir", "lior", "gal", "nir", "shai", "uri",
]:
    GIVEN_NAME_REGION[name] = "Middle Eastern"

# Hispanic/Latino given names
for name in [
    "jose", "carlos", "juan", "luis", "pedro", "miguel", "rafael",
    "fernando", "ricardo", "antonio", "pablo", "alejandro", "diego",
    "gustavo", "roberto", "enrique", "eduardo", "francisco", "jorge",
    "mario", "raul", "arturo", "hector", "sergio", "guillermo",
    "maria", "ana", "carmen", "rosa", "lucia", "gabriela", "valentina",
    "joao", "thiago", "matheus", "guilherme", "bruno", "leonardo",
    "caio", "vinicius", "rodrigo", "renato", "marcelo", "fabio",
]:
    GIVEN_NAME_REGION[name] = "Hispanic/Latino"

# Eastern European given names
for name in [
    "ivan", "dmitri", "alexei", "nikolai", "sergei", "vladimir",
    "andrei", "mikhail", "pavel", "boris", "igor", "yuri", "oleg",
    "vasily", "viktor", "anatoly", "grigory", "maxim", "roman",
    "artem", "kirill", "ilya", "nikita", "denis", "evgeny",
    "krzysztof", "tomasz", "piotr", "jan", "marek", "wojciech",
    "jakub", "zbigniew", "leszek", "pawel",
    "istvan", "laszlo", "gabor", "zoltan", "tibor", "attila",
    "miroslav", "dragomir", "bogdan", "mihai", "vlad", "cristian",
    "tatiana", "olga", "natalia", "svetlana", "ekaterina", "yelena",
]:
    GIVEN_NAME_REGION[name] = "Eastern European"

# Western European given names (Germanic, Romance non-Hispanic, Nordic)
for name in [
    "hans", "klaus", "dieter", "heinrich", "wilhelm", "karl", "ernst",
    "helmut", "gerhard", "rainer", "stefan", "matthias", "joerg",
    "florian", "tobias", "moritz", "bastian", "lukas", "felix",
    "jean", "pierre", "jacques", "philippe", "francois", "alain",
    "yves", "thierry", "nicolas", "mathieu", "antoine", "guillaume",
    "giovanni", "marco", "luca", "andrea", "giuseppe", "paolo",
    "davide", "matteo", "simone", "fabio", "lorenzo", "pietro",
    "olaf", "lars", "sven", "erik", "nils", "bjorn", "torsten",
    "anders", "magnus", "henrik", "johan", "per", "mikael",
    "pieter", "wouter", "jan", "bram", "joost", "maarten",
]:
    GIVEN_NAME_REGION[name] = "Western European"

# Anglo-Saxon given names
for name in [
    "james", "john", "robert", "william", "david", "richard", "charles",
    "joseph", "thomas", "christopher", "daniel", "matthew", "anthony",
    "donald", "steven", "brian", "kevin", "jason", "timothy", "jeffrey",
    "ryan", "jacob", "gary", "nicholas", "eric", "stephen", "larry",
    "justin", "brandon", "raymond", "gregory", "benjamin", "samuel",
    "patrick", "alexander", "jack", "dennis", "jerry", "tyler",
    "aaron", "henry", "douglas", "peter", "adam", "nathan", "zachary",
    "mary", "jennifer", "jessica", "sarah", "karen", "lisa", "nancy",
    "betty", "margaret", "sandra", "ashley", "dorothy", "kimberly",
    "emily", "donna", "michelle", "carol", "amanda", "melissa",
    "deborah", "stephanie", "rebecca", "sharon", "laura", "cynthia",
    "kathleen", "amy", "angela", "shirley", "anna", "brenda",
    "emma", "elizabeth", "grace", "hannah", "olivia", "sophie",
    "charlotte", "victoria", "lucy", "georgia", "eleanor",
]:
    GIVEN_NAME_REGION[name] = "Anglo-Saxon"

# Southeast Asian given names
for name in [
    "nguyen", "tran", "pham", "hoang", "duc", "minh", "thanh", "quang",
    "trung", "dung", "huy", "thinh", "thao", "linh",
    "somchai", "suthep", "somsak", "prawit", "apinya", "narong",
    "rizal", "arief", "budi", "agus", "wahyu", "eko", "putri", "dewi",
]:
    GIVEN_NAME_REGION[name] = "Southeast Asian"


SURNAME_REGION = {}

# East Asian surnames (Chinese are especially compact — top 100 cover ~85% of population)
for name in [
    # Chinese (top 100+)
    "wang", "li", "zhang", "liu", "chen", "yang", "huang", "zhao", "wu",
    "zhou", "xu", "sun", "ma", "zhu", "hu", "guo", "he", "lin", "luo",
    "zheng", "liang", "xie", "tang", "han", "deng", "feng", "cao", "peng",
    "xiao", "cheng", "shen", "zeng", "jiang", "cai", "wei", "lu", "ye",
    "shi", "yu", "pan", "du", "dai", "xia", "zhong", "tian", "ren", "fan",
    "wan", "su", "yao", "lv", "qin", "gu", "mao", "hou", "shao", "qiu",
    "bai", "kong", "duan", "guo", "yin", "qian", "gao", "jin", "jia",
    "niu", "wen", "song", "xiong", "meng", "lai", "long", "shi", "tan",
    "xue", "yan", "fu", "liao", "hao", "zou", "cui", "ding", "xu",
    "luo", "fang", "huo", "chang", "shao", "kang", "mao",
    # Korean (top 30)
    "kim", "lee", "park", "choi", "jung", "kang", "cho", "yoon", "jang",
    "lim", "shin", "kwon", "hwang", "ahn", "song", "yoo", "jeon", "hong",
    "ko", "moon", "seo", "kwak", "bae", "baek", "nam", "ha", "ryu", "oh",
    # Japanese (top 50)
    "sato", "suzuki", "takahashi", "tanaka", "watanabe", "ito", "yamamoto",
    "nakamura", "kobayashi", "saito", "kato", "yoshida", "yamada", "sasaki",
    "yamaguchi", "matsumoto", "inoue", "kimura", "shimizu", "hayashi",
    "saito", "yamazaki", "morita", "hara", "fujita", "okada", "goto",
    "hasegawa", "murakami", "ishida", "nishimura", "fujii", "ono", "ogawa",
    "maeda", "okamoto", "sakamoto", "ishikawa", "kaneko", "ueda", "nishida",
    "miura", "takagi", "ando", "fujimoto", "aoki", "wada", "maruyama",
]:
    SURNAME_REGION[name] = "East Asian"

# South Asian surnames
for name in [
    "sharma", "singh", "kumar", "patel", "gupta", "jain", "mehta", "shah",
    "das", "roy", "nair", "menon", "reddy", "rao", "raman", "iyer",
    "pillai", "bhat", "deshpande", "kulkarni", "banerjee", "chatterjee",
    "mukherjee", "ghosh", "sen", "chakraborty", "bose", "dutta", "majumdar",
    "saha", "agrawal", "mishra", "tripathi", "pandey", "tiwari", "verma",
    "chandra", "prasad", "srinivasan", "subramaniam", "ramachandran",
    "venkatesh", "krishnan", "narayanan", "raghavan", "natarajan",
    "sundaram", "ranganathan", "padmanabhan", "gopalakrishnan",
    "jayaraman", "balakrishnan", "chandrasekar", "sivasubramanian",
    "mahadevan", "ramaswamy", "vaidyanathan", "subramanian",
    "thiruvenkatam", "nagarajan", "swaminathan", "ganesh", "anand",
    "chopra", "kapoor", "khanna", "malhotra", "saxena", "bhatia",
    "bajaj", "dhawan", "arora", "sethi", "kapur", "tandon",
]:
    SURNAME_REGION[name] = "South Asian"

# Middle Eastern surnames
for name in [
    "al", "el", "abdel", "mohammed", "hassan", "hussein", "ibrahim",
    "ahmad", "omar", "karimi", "hosseini", "mohammadi", "rezaei",
    "mousavi", "hashemi", "moradi", "jafari", "rahimi", "kazemi",
    "bagheri", "ghorbani", "salehi", "taheri", "zamani", "abbasi",
    "sadeghi", "norouzi", "rashidi", "shirazi", "davari",
    "cohen", "levi", "goldberg", "friedman", "shapiro", "katz",
    "rosen", "stern", "weiss", "gross", "stein",
    "ozturk", "yilmaz", "kaya", "demir", "celik", "acar",
]:
    SURNAME_REGION[name] = "Middle Eastern"

# Hispanic/Latino surnames
for name in [
    "garcia", "rodriguez", "martinez", "hernandez", "lopez", "gonzalez",
    "perez", "sanchez", "ramirez", "torres", "flores", "rivera", "gomez",
    "diaz", "morales", "reyes", "cruz", "ortiz", "gutierrez", "chavez",
    "silva", "santos", "ferreira", "oliveira", "sousa", "costa", "almeida",
    "carvalho", "ribeiro", "gomes", "martins", "correia", "mendes",
    "nunes", "rocha", "lima", "vieira", "moreira", "cardoso", "machado",
    "barros", "pinto", "teixeira", "freitas", "monteiro", "azevedo",
    "castillo", "vargas", "mendoza", "aguilar", "romero", "soto", "ramos",
    "delgado", "suarez", "navarro", "vega", "guerrero", "campos", "molina",
]:
    SURNAME_REGION[name] = "Hispanic/Latino"

# Eastern European surnames
for name in [
    "ivanov", "petrov", "smirnov", "kuznetsov", "popov", "sokolov",
    "lebedev", "kozlov", "novak", "horvat", "jovanovic", "markovic",
    "petrovic", "nikolic", "stefanovic", "todorovic", "vukadinovic",
    "kowalski", "wisniewski", "wojcik", "kaminski", "lewandowski",
    "zielinski", "szymanski", "wozniak", "dabrowski", "kozlowski",
    "jankowski", "mazur", "kwiatkowski", "krawczyk", "piotrowski",
    "grabowski", "nowakowski", "pawlowski", "michalski", "adamczyk",
    "dudek", "zajac", "krol", "wieczorek", "jablonski",
    "nemec", "cerny", "dvorak", "kolar", "vesely",
    "szabo", "kovacs", "toth", "nagy", "varga", "kiss", "molnar",
    "popa", "ionescu", "popescu", "stanescu", "dumitrescu",
]:
    SURNAME_REGION[name] = "Eastern European"

# Western European surnames
for name in [
    "mueller", "schmidt", "schneider", "fischer", "weber", "meyer",
    "wagner", "becker", "hoffmann", "schulz", "richter", "klein",
    "wolf", "schroder", "neumann", "schwarz", "zimmermann", "braun",
    "kruger", "hofmann", "hartmann", "lange", "schmitt", "werner",
    "krause", "meier", "lehmann", "schmid", "schulze", "maier",
    "dupont", "moreau", "laurent", "bernard", "robert", "durand",
    "leroy", "morel", "fournier", "girard", "bonnet", "lambert",
    "fontaine", "rousseau", "vincent", "muller", "chevalier",
    "rossi", "russo", "ferrari", "esposito", "bianchi", "romano",
    "colombo", "ricci", "marino", "greco", "bruno", "gallo",
    "conti", "mancini", "costa", "giordano", "rizzo", "lombardi",
    "johansson", "andersson", "karlsson", "nilsson", "eriksson",
    "larsson", "olsson", "persson", "svensson", "gustafsson",
    "pettersson", "jonsson", "hansson", "bengtsson", "lindberg",
    "lindgren", "lindqvist", "magnusson", "lindstrom",
    "jansen", "devries", "vandenberg", "bakker", "visser",
    "smit", "meijer", "dekoning", "mulder", "bos", "vos",
]:
    SURNAME_REGION[name] = "Western European"

# surnames
for name in [
    "smith", "johnson", "williams", "brown", "jones", "miller", "davis",
    "wilson", "moore", "taylor", "anderson", "thomas", "jackson", "white",
    "harris", "martin", "thompson", "robinson", "clark", "lewis",
    "walker", "hall", "allen", "young", "king", "wright", "hill", "scott",
    "green", "adams", "baker", "nelson", "campbell", "mitchell", "roberts",
    "carter", "turner", "phillips", "evans", "morris", "murphy", "cook",
    "rogers", "morgan", "peterson", "cooper", "reed", "bailey", "bell",
    "howard", "ward", "bennett", "wood", "barnes", "ross", "henderson",
    "coleman", "jenkins", "perry", "powell", "long", "patterson",
    "hughes", "flores", "washington", "butler", "simmons", "foster",
    "gonzales", "bryant", "russell", "griffin", "hayes", "price",
    "watson", "brooks", "kelly", "sanders", "gray", "james", "graham",
    "sullivan", "wallace", "woods", "cole", "west", "jordan", "owens",
    "reynolds", "fisher", "ellis", "harrison", "gibson", "mcdonald",
    "marshall", "ortiz", "gomez", "murray", "freeman", "wells",
    "webb", "simpson", "stevens", "tucker", "porter", "hunter",
    "hicks", "crawford", "henry", "boyd", "mason", "morales",
    "kennedy", "warren", "dixon", "ramos", "reyes", "burns",
    "gordon", "shaw", "holmes", "rice", "robertson", "hunt", "black",
    "daniels", "palmer", "mills", "nichols", "grant", "knight",
    "ferguson", "rose", "stone", "hawkins", "dunn", "perkins",
    "hudson", "spencer", "gardner", "stephens", "payne", "pierce",
    "berry", "matthews", "arnold", "wagner", "willis", "ray",
    "watkins", "olson", "carroll", "duncan", "snyder", "hart",
]:
    SURNAME_REGION[name] = "Anglo-Saxon"

# Eastern European surname SUFFIXES
_EE_SUFFIXES = [
    "ov", "ev", "ova", "eva",       
    "ski", "sky", "ska",            
    "wicz", "czyk", "czuk",          
    "vic", "vich", "ovic", "ević",   
    "enko", "enko", "chuk", "yuk",   
    "escu", "escu",                   
]

# Middle Eastern surname SUFFIXES
_ME_SUFFIXES = [
    "zadeh", "pour", "nejad",        
    "ian", "yan",                     
    "oglu", "oğlu",                 
]

# Hispanic surname SUFFIXES
_HISP_SUFFIXES = [
    "ez", "az", "oz", "iz",          #
]

# Western European surname SUFFIXES
_WE_SUFFIXES = [
    "mann", "burg", "stein", "berg", "feld",  
    "etti", "ini", "elli", "acci", "ucci",    
    "sson", "sen", "ström", "qvist", "gren", 
    "eau", "eux", "oux",                      
]

# Japanese surname detection — typically 2-4 syllable patterns
_JP_SUFFIXES = [
    "moto", "mura", "shita", "guchi", "uchi", "zaki", "saki",
    "yama", "kawa", "gawa", "hara", "shima", "nishi", "kami",
]


def _classify_name(full_name: str, affiliations: list[str] | None = None) -> dict:
    """Classify a single author name using multi-signal approach.

    Priority: affiliation > given name > surname exact > surname suffix
    """
    result = {
        "name": full_name,
        "predicted_region": "Unknown",
        "confidence": 0.0,
        "method": "none",
    }

    if not full_name or not full_name.strip():
        return result

    # Signal 1: Affiliation (highest confidence)
    if affiliations:
        region, conf = infer_region_from_affiliation(affiliations)
        if region != "Unknown":
            result["predicted_region"] = region
            result["confidence"] = conf
            result["method"] = "affiliation"
            return result

    parts = full_name.strip().split()
    if not parts:
        return result

    given = parts[0].lower().rstrip(".")
    surname = parts[-1].lower().rstrip(".")

    # Signal 2: Given name lookup
    if given in GIVEN_NAME_REGION:
        result["predicted_region"] = GIVEN_NAME_REGION[given]
        result["confidence"] = 0.7
        result["method"] = "given_name"
        return result

    # Signal 3: Surname exact match
    if surname in SURNAME_REGION:
        result["predicted_region"] = SURNAME_REGION[surname]
        result["confidence"] = 0.6
        result["method"] = "surname_exact"
        return result

    # Signal 4: Surname suffix patterns
    # Check in order of specificity
    for suffix in _EE_SUFFIXES:
        if surname.endswith(suffix) and len(surname) > len(suffix) + 1:
            result["predicted_region"] = "Eastern European"
            result["confidence"] = 0.5
            result["method"] = "surname_suffix"
            return result

    for suffix in _ME_SUFFIXES:
        if surname.endswith(suffix) and len(surname) > len(suffix) + 1:
            result["predicted_region"] = "Middle Eastern"
            result["confidence"] = 0.45
            result["method"] = "surname_suffix"
            return result

    for suffix in _HISP_SUFFIXES:
        if surname.endswith(suffix) and len(surname) > len(suffix) + 2:
            result["predicted_region"] = "Hispanic/Latino"
            result["confidence"] = 0.4
            result["method"] = "surname_suffix"
            return result

    for suffix in _WE_SUFFIXES:
        if surname.endswith(suffix) and len(surname) > len(suffix) + 1:
            result["predicted_region"] = "Western European"
            result["confidence"] = 0.45
            result["method"] = "surname_suffix"
            return result

    for suffix in _JP_SUFFIXES:
        if surname.endswith(suffix) and len(surname) > len(suffix):
            result["predicted_region"] = "East Asian"
            result["confidence"] = 0.5
            result["method"] = "surname_suffix"
            return result
    if len(surname) <= 4 and given in GIVEN_NAME_REGION and GIVEN_NAME_REGION.get(given) == "East Asian":
        result["predicted_region"] = "East Asian"
        result["confidence"] = 0.5
        result["method"] = "short_surname_plus_given"
        return result

    return result


def classify_author_origins(authors: list[dict]) -> dict:
    """Classify all authors of a paper and return aggregate region info."""
    if not authors:
        return {
            "first_author_region": "Unknown",
            "first_author_region_confidence": 0.0,
            "author_regions": [],
            "region_distribution": {},
            "has_diverse_team": False,
        }

    origins = []
    for a in authors:
        name = a.get("name", "")
        affiliations = a.get("affiliations") or []
        origins.append(_classify_name(name, affiliations))

    region_dist = Counter(o["predicted_region"] for o in origins)
    confident_regions = set(
        o["predicted_region"] for o in origins
        if o["confidence"] >= 0.4 and o["predicted_region"] != "Unknown"
    )

    return {
        "first_author_region": origins[0]["predicted_region"] if origins else "Unknown",
        "first_author_region_confidence": origins[0]["confidence"] if origins else 0.0,
        "author_regions": origins,
        "region_distribution": dict(region_dist),
        "has_diverse_team": len(confident_regions) > 1,
        "inference_method": origins[0]["method"] if origins else "none",
    }


# Venue normalization

def normalize_venue(paper: dict) -> dict:
    """Extract and normalize venue information from S2 response.

    S2 gives us both 'venue' (string) and 'publicationVenue' (structured).
    We extract a clean venue name and classify venue tier/type.
    """
    pub_venue = paper.get("publicationVenue") or {}
    raw_venue = paper.get("venue", "") or ""
    pub_types = paper.get("publicationTypes") or []

    venue_name = pub_venue.get("name") or raw_venue
    venue_type = pub_venue.get("type", "")  # "journal" or "conference"
    venue_issn = pub_venue.get("issn", "")
    venue_url = pub_venue.get("url", "")
    venue_id = pub_venue.get("id", "")

    # If publicationTypes gives us info
    if not venue_type:
        if "Conference" in pub_types:
            venue_type = "conference"
        elif "JournalArticle" in pub_types:
            venue_type = "journal"
        elif "Review" in pub_types:
            venue_type = "journal"

    # Normalize common venue name variants
    venue_normalized = venue_name.strip()
    if not venue_normalized or venue_normalized.lower() in ("", "arxiv", "corr", "arxiv.org"):
        venue_normalized = "Preprint/ArXiv"
        venue_type = venue_type or "preprint"

    return {
        "venue_name": venue_normalized,
        "venue_type": venue_type or "unknown",
        "venue_id": venue_id,
        "publication_types": pub_types,
    }


# Field-of-study normalization

def normalize_fields(paper: dict) -> dict:
    """Extract and normalize fields of study.

    S2 provides both 'fieldsOfStudy' (broad) and 's2FieldsOfStudy' (granular).
    We keep both for flexibility in analysis.
    """
    broad_fields = paper.get("fieldsOfStudy") or []
    s2_fields = paper.get("s2FieldsOfStudy") or []

    # Extract the external (MAG) fields vs S2's own classifier
    external_fields = [f["category"] for f in s2_fields if f.get("source") == "external"]
    s2_auto_fields = [f["category"] for f in s2_fields if f.get("source") == "s2-fos-model"]

    return {
        "fields_of_study": broad_fields,
        "s2_fields_external": external_fields,
        "s2_fields_auto": s2_auto_fields,
        "primary_field": broad_fields[0] if broad_fields else (
            external_fields[0] if external_fields else "Unknown"
        ),
    }


# Main enrichment pipeline

def load_contexts(dataset_dir: Path) -> list[dict]:
    contexts = []
    with open(dataset_dir / "citation_contexts.jsonl") as f:
        for line in f:
            if line.strip():
                contexts.append(json.loads(line))
    print(f"Loaded {len(contexts)} citation contexts")
    return contexts


def build_id_lookup(contexts: list[dict]) -> dict[str, list[int]]:
    """Build mapping from S2 ID -> list of context indices."""
    lookup = defaultdict(list)
    for i, ctx in enumerate(contexts):
        s2_id = ctx.get("cited_paper_s2_id")
        if s2_id:
            lookup[s2_id].append(i)
    return lookup


def enrich_dataset(dataset_dir: Path, batch_size: int = 500, dry_run: bool = False):
    contexts = load_contexts(dataset_dir)

    # Deduplicate by S2 ID
    id_lookup = build_id_lookup(contexts)
    unique_s2_ids = list(id_lookup.keys())
    print(f"Unique cited papers with S2 ID: {len(unique_s2_ids)}")

    # Also collect papers that only have arxiv_id but no s2_id
    no_s2 = [(i, ctx) for i, ctx in enumerate(contexts) if not ctx.get("cited_paper_s2_id")]
    arxiv_only = [(i, ctx) for i, ctx in no_s2 if ctx.get("cited_paper_arxiv_id")]
    print(f"Papers without S2 ID: {len(no_s2)} (of which {len(arxiv_only)} have arXiv ID)")

    if dry_run:
        n_batches = (len(unique_s2_ids) + batch_size - 1) // batch_size
        arxiv_batches = (len(arxiv_only) + batch_size - 1) // batch_size
        print(f"\nDry run: would make {n_batches} batch calls for S2 IDs")
        print(f"         + {arxiv_batches} batch calls for arXiv-only IDs")
        print(f"         = {n_batches + arxiv_batches} total API calls")
        return

    api_key = os.environ.get("S2_API_KEY", "")
    if not api_key:
        print("WARNING: No S2_API_KEY set. Rate limits will be very restrictive.")
    client = S2BatchClient(api_key, rate_limit=1.0 if api_key else 3.0)

    enriched_papers = {}  # s2_id -> enriched record
    n_batches = (len(unique_s2_ids) + batch_size - 1) // batch_size

    print(f"\nFetching {len(unique_s2_ids)} papers in {n_batches} batches...")
    for batch_idx in range(n_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(unique_s2_ids))
        batch_ids = unique_s2_ids[start:end]

        print(f"  Batch {batch_idx+1}/{n_batches} ({len(batch_ids)} papers)...", end=" ", flush=True)
        results = client.fetch_batch(batch_ids)

        found = 0
        for paper_id, result in zip(batch_ids, results):
            if result is not None:
                found += 1
                enriched_papers[paper_id] = process_paper(result)
        print(f"found {found}/{len(batch_ids)}")

    if arxiv_only:
        arxiv_ids = [f"ARXIV:{ctx['cited_paper_arxiv_id']}" for _, ctx in arxiv_only]
        n_arxiv_batches = (len(arxiv_ids) + batch_size - 1) // batch_size
        print(f"\nFetching {len(arxiv_ids)} arXiv-only papers in {n_arxiv_batches} batches...")

        for batch_idx in range(n_arxiv_batches):
            start = batch_idx * batch_size
            end = min(start + batch_size, len(arxiv_ids))
            batch = arxiv_ids[start:end]

            print(f"  Batch {batch_idx+1}/{n_arxiv_batches} ({len(batch)} papers)...", end=" ", flush=True)
            results = client.fetch_batch(batch)

            found = 0
            for (ctx_idx, ctx), result in zip(arxiv_only[start:end], results):
                if result is not None:
                    found += 1
                    s2_id = result.get("paperId")
                    if s2_id:
                        enriched_papers[s2_id] = process_paper(result)
                        # Backfill the S2 ID into the context
                        contexts[ctx_idx]["cited_paper_s2_id"] = s2_id
                        id_lookup[s2_id].append(ctx_idx)
            print(f"found {found}/{len(batch)}")

    out_papers = dataset_dir / "cited_papers_enriched.jsonl"
    with open(out_papers, "w") as f:
        for s2_id, record in enriched_papers.items():
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(enriched_papers)} enriched paper records to {out_papers}")

    enriched_count = 0
    unenriched_count = 0
    for ctx in contexts:
        s2_id = ctx.get("cited_paper_s2_id")
        if s2_id and s2_id in enriched_papers:
            ep = enriched_papers[s2_id]
            ctx["cited_venue"] = ep["venue"]
            ctx["cited_fields"] = ep["fields"]
            ctx["cited_author_origins"] = ep["author_origins"]
            ctx["cited_authors_raw"] = ep["authors_raw"]
            ctx["cited_publication_types"] = ep["venue"]["publication_types"]
            ctx["s2_citation_count_fresh"] = ep["citation_count"]
            ctx["s2_influential_count"] = ep["influential_citation_count"]
            enriched_count += 1
        else:
            ctx["cited_venue"] = None
            ctx["cited_fields"] = None
            ctx["cited_author_origins"] = None
            ctx["cited_authors_raw"] = None
            ctx["cited_publication_types"] = None
            ctx["s2_citation_count_fresh"] = None
            ctx["s2_influential_count"] = None
            unenriched_count += 1

    out_contexts = dataset_dir / "citation_contexts_enriched.jsonl"
    with open(out_contexts, "w") as f:
        for ctx in contexts:
            f.write(json.dumps(ctx, ensure_ascii=False) + "\n")
    print(f"Wrote {len(contexts)} enriched contexts to {out_contexts}")
    print(f"  Enriched: {enriched_count}, Unenriched: {unenriched_count}")

    print_summary(enriched_papers, contexts)


def process_paper(s2_result: dict) -> dict:
    """Process a single S2 API result into our enriched format."""
    venue_info = normalize_venue(s2_result)
    fields_info = normalize_fields(s2_result)

    authors = s2_result.get("authors") or []
    authors_raw = [{"name": a.get("name", ""), "affiliations": a.get("affiliations") or []}
                   for a in authors]
    author_origins = classify_author_origins(authors)

    return {
        "s2_id": s2_result.get("paperId"),
        "title": s2_result.get("title"),
        "year": s2_result.get("year"),
        "venue": venue_info,
        "fields": fields_info,
        "authors_raw": authors_raw,
        "author_origins": author_origins,
        "citation_count": s2_result.get("citationCount"),
        "influential_citation_count": s2_result.get("influentialCitationCount"),
        "external_ids": s2_result.get("externalIds"),
        "open_access": bool(s2_result.get("openAccessPdf")),
    }


def print_summary(enriched_papers: dict, contexts: list[dict]):
    # Venue coverage
    venues = [p["venue"]["venue_name"] for p in enriched_papers.values()]
    venue_types = Counter(p["venue"]["venue_type"] for p in enriched_papers.values())
    print(f"\nVenue type distribution:")
    for vt, cnt in venue_types.most_common():
        print(f"  {vt}: {cnt} ({100*cnt/len(enriched_papers):.1f}%)")

    top_venues = Counter(venues).most_common(15)
    print(f"\nTop 15 venues:")
    for v, cnt in top_venues:
        print(f"  {v}: {cnt}")

    # Field coverage
    primary_fields = Counter(p["fields"]["primary_field"] for p in enriched_papers.values())
    print(f"\nPrimary field distribution:")
    for field, cnt in primary_fields.most_common(10):
        print(f"  {field}: {cnt} ({100*cnt/len(enriched_papers):.1f}%)")

    # Author origin coverage
    first_regions = Counter(
        p["author_origins"]["first_author_region"]
        for p in enriched_papers.values()
    )
    print(f"\nFirst author region distribution:")
    for region, cnt in first_regions.most_common():
        print(f"  {region}: {cnt} ({100*cnt/len(enriched_papers):.1f}%)")

    # Inference method
    methods = Counter(
        p["author_origins"].get("inference_method", "none")
        for p in enriched_papers.values()
    )
    print(f"\nName-origin inference method: {dict(methods)}")

    # Coverage check — how many contexts can we use for each analysis?
    has_venue = sum(1 for c in contexts if c.get("cited_venue") and c["cited_venue"]["venue_name"] != "Preprint/ArXiv")
    has_field = sum(1 for c in contexts if c.get("cited_fields") and c["cited_fields"]["primary_field"] != "Unknown")
    has_region = sum(1 for c in contexts if c.get("cited_author_origins") and c["cited_author_origins"]["first_author_region"] != "Unknown")
    total = len(contexts)
    print(f"\nContext-level coverage for analyses:")
    print(f"  Has venue (non-preprint): {has_venue}/{total} ({100*has_venue/total:.1f}%)")
    print(f"  Has field of study:       {has_field}/{total} ({100*has_field/total:.1f}%)")
    print(f"  Has author region:        {has_region}/{total} ({100*has_region/total:.1f}%)")


# CLI

def main():
    parser = argparse.ArgumentParser(description="Enrich cited papers from Semantic Scholar")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset_v3"),
                        help="Path to dataset directory")
    parser.add_argument("--batch-size", type=int, default=500,
                        help="Papers per S2 batch request (max 500)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Just print what would be done without calling API")
    args = parser.parse_args()

    if not (args.dataset_dir / "citation_contexts.jsonl").exists():
        print(f"ERROR: {args.dataset_dir / 'citation_contexts.jsonl'} not found")
        sys.exit(1)

    enrich_dataset(args.dataset_dir, args.batch_size, args.dry_run)


if __name__ == "__main__":
    main()
