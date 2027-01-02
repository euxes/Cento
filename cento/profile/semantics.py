"""16-Class Classical Chinese Semantic Bitmask Engine (`uint16`) (§5.1.3, §6.2).

Constructs the 16-bit classical poetry semantic dictionary from deterministic
public-domain / academic sources WITHOUT any leakage from the held-out 50%
`訓蒙駢句` blind evaluation split (odd `RHYME_30` rhyme subpages `idx % 2 == 1`):
1. Authoritative closed classical domain sets (astronomy, geography, seasons,
   flora, fauna, architecture, artifacts, food/gems, human/body, literature/office,
   numbers/measures, colors/light, directions/space, stems-branches/proper names,
   emotion/senses, actions/states).
2. Wikisource《爾雅》19 chapters (`釋詁`..`釋畜`).
3. HIT《同義詞詞林擴展版》converted to Canonical Traditional Chinese across all 95
   second-level categories (1-char entries -> character dictionary; 2-char entries ->
   compound dictionary `word2_masks`).
4. Train-only Duiyun coverage fill (strictly excluding every unordered pair `{a, b}`
   present in the 15 odd-indexed `訓蒙駢句` holdout subpages) + 38 Unicode Kangxi
   semantic radical blocks fallback.
5. Dynamic in-context UPOS pruning & morphological feature enrichment (e.g., when
   `"潭影空人心"` tags `空` at predicate slot as `VERB`, nominal sky/geography bits
   are pruned cleanly).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
from typing import Any

import opencc

from cento.constants import (
    DATASETS_DIR,
    EXTERNAL_DATA_DIR,
    FRAME_PRED_TAILS,
    FRAME_PREP_HEADS,
    FUNCTION_CHARS,
    FUNCTION_UPOS_IDS,
    NOMINAL_SEM_MASK,
    SEM_BIT_ACTION_STATE,
    SEM_BIT_ARCHITECTURE,
    SEM_BIT_ARTIFACT,
    SEM_BIT_ASTRONOMY,
    SEM_BIT_COLOR_LIGHT,
    SEM_BIT_DIRECTION_LOC,
    SEM_BIT_EMOTION_SENSE,
    SEM_BIT_FAUNA,
    SEM_BIT_FLORA,
    SEM_BIT_FOOD_GEM,
    SEM_BIT_GEOGRAPHY,
    SEM_BIT_HUMAN_BODY,
    SEM_BIT_LIT_OFFICE,
    SEM_BIT_NUMBER_MEAS,
    SEM_BIT_SEASON_TIME,
    SEM_BIT_STEM_PROPER,
    SEMANTIC_CLASSES,
    SEMANTIC_CLASSES_SIMP,
)
from cento.profile.rhyme import normalize_trad_variants
from cento.profile.upos import (
    CLASSICAL_LIANMIAN_UPOS,
    ClassicalUposTagger,
    UposTagResult,
    _find_lianmian_spans,
    detect_prepositional_frame_slots,
    resolve_lexical_word_spans,
)

PROFILE_SOURCES_DIR: Path = EXTERNAL_DATA_DIR / "profile_sources"
DEFAULT_ERYA_PATH: Path = PROFILE_SOURCES_DIR / "erya.wikitext"
DEFAULT_CILIN_PATH: Path = PROFILE_SOURCES_DIR / "哈工大社会计算与信息检索研究中心同义词词林扩展版.txt"
DEFAULT_LIWENG_PATH: Path = PROFILE_SOURCES_DIR / "liweng_duiyun.json"
DEFAULT_XUNMENG_PATH: Path = PROFILE_SOURCES_DIR / "xunmeng_pianju.json"

# Canonical 30 Pingshui Ping-tone subpage order (`0..29`):
# EVEN indices (0, 2, ..., 28) -> train/dictionary allowed
# ODD indices (1, 3, ..., 29) -> Go/No-Go #2 blind holdout ONLY (ZERO dictionary access!)
RHYME_30: tuple[str, ...] = (
    "東一", "冬二", "江三", "支四", "微五",
    "魚六", "虞七", "齊八", "佳九", "灰十",
    "真十一", "文十二", "元十三", "寒十四", "刪十五",
    "先一", "蕭二", "肴三", "豪四", "歌五",
    "麻六", "陽七", "庚八", "青九", "蒸十",
    "尤十一", "侵十二", "覃十三", "鹽十四", "咸十五",
)

_S2T = opencc.OpenCC("s2t")

_NUMERAL_CHARS: frozenset[str] = frozenset(
    "一二三四五六七八九十百千萬億半雙兩幾數零壹貳參肆伍陸柒捌玖拾佰仟"
)
_PRE_VERB_ADVERBS: frozenset[str] = frozenset(
    "正初猶更逾已方欲漸乍新微半自空獨相共皆俱盡悉忽早終常暫永還復又亦尚且漫徒頻屢"
)

# Word-context disambiguation tables for polysemous astronomy / stem-proper vs secular nouns (Issue #10 Bug 4, #11 §3)
_NIU_ASTRONOMY_WORDS: frozenset[str] = frozenset(
    {"牽牛", "牛女", "女牛", "牛斗", "斗牛", "牛宿", "牛星", "牛郎", "牛津", "牛渚"}
)
_NIU_PURE_STAR_WORDS: frozenset[str] = frozenset({"牛斗", "斗牛", "牛宿", "牛星"})
_NIU_SECULAR_PARTNERS: frozenset[str] = frozenset(
    "肥瘦黃白青黑烏水老小大野耕牧放騎驅鞭叱飯飼養屠椎烹殺買賣土泥石鐵木銅金夔犀犛乳童兒翁"
    "一雙百千群眾羊馬犢畜豕豚犬雞鵝驢騾角背蹄毛尾皮衣車欄刀喘眠行飲犁"
)
_STAR_RIVER_CONTEXT_CHARS: frozenset[str] = frozenset("星宿漢河霄銀鵲織女斗箕參商辰")

_DOU_SECULAR_WORDS: frozenset[str] = frozenset(
    {
        "斗酒", "酒斗", "金斗", "玉斗", "銀斗", "銅斗", "鐵斗", "刁斗", "熨斗", "漏斗",
        "水斗", "米斗", "粟斗", "量斗", "升斗", "斛斗", "斗升", "斗斛", "斗筲", "斗粟",
        "斗米", "斗水", "斗祿", "斗室", "斗帳", "斗笠", "斗印", "斗大", "市斗",
    }
)
_DOU_ARTIFACT_WORDS: frozenset[str] = frozenset(
    {
        "斗酒", "酒斗", "金斗", "玉斗", "銀斗", "銅斗", "鐵斗", "刁斗", "熨斗", "漏斗",
        "水斗", "斗帳", "斗笠", "斗印",
    }
)
_NV_ASTRONOMY_WORDS: frozenset[str] = frozenset(
    {"牛女", "女牛", "織女", "女宿", "女星", "須女", "天女", "素女", "青女", "仙女", "神女"}
)
_YAN_FAUNA_PARTNERS: frozenset[str] = frozenset(
    "新歸飛雙乳雛紫白春秋海野沙堂梁巢語啼鶯雀子羽翼尾泥簾幕花柳社故舊孤獨百千掠蹴舞棲宿來去"
)
_JIA_ARTIFACT_PARTNERS: frozenset[str] = frozenset(
    "鐵金銀銅皮犀鱗兵戈冑士馬卒衣裳解棄擐披帶卸捲藏爪指龜"
)
_FLORA_CONTEXT_PARTNERS: frozenset[str] = frozenset(
    "桃梅杏梨花樹枝葉實果園林蹊芳春苦瓜若蘅柳竹松草木紅白青綠紫黃摘採種栽開落"
)
_DAOIST_LAO_WORDS: frozenset[str] = frozenset({"莊老", "老莊", "黃老", "老子", "老聃", "老氏", "李老"})
_ELDER_LAO_WORDS: frozenset[str] = frozenset(
    {"禪老", "長老", "父老", "野老", "遺老", "故老", "耆老", "國老", "社老", "村老", "溪老", "山老", "詩老", "老人", "老翁", "老夫", "老僧", "老衲"}
)
_MONASTIC_CHAN_WORDS: frozenset[str] = frozenset({"禪老", "禪師", "禪僧", "禪客", "禪衲", "禪侶", "禪友", "禪伯", "禪翁"})

# Authoritative classical poetic core sets (<=2 natural classical bits per character)
_CLOSED_CLASSICAL_SETS: dict[int, str] = {
    0: "天日月星辰雲雨風霜雪露雷電霞霧虹霓煙霄漢穹晴陰暉曜魄蟾斗參商牛女嵐靄霾霰霆霽曙乾空冥氣火冰雹曉夜朝暮晨昏晝宵",
    1: "地山水江河湖海溪谿澗谷壑峰嶺巖岫巒嶂崖岸洲渚汀沙石泉波濤浪潮汐潭淵池沼塘浦津渡灘瀨川澤野原郊田疇隴畝塵泥土埃塞關城郭村墟徑路途道坡堤洞窟穴島嶼溟瀛岳嶽嵩華泰衡湘淮渭涇洛灞陵坤疆橋臺亭園驛畹頃",
    2: "春夏秋冬歲年時節日月辰朝暮晨昏曉夜宵晝午夕旦夙昔今古早晚更漏刻旬載紀世代稔臘伏社儺寒暑炎涼冷暖朔望初終永常暫久",
    3: "草木花葉枝條根莖芽蕊萼蒂實果林樹森叢松柏竹梅蘭菊柳桃李杏梨荷蓮藕菱蘆葦荻蘋藻苔蘚薇蕨芝蕙芷蘅茅蓬蒿艾桑麻槐榆桐梧楓桂樟楠杉檜椿楸楊棠榴橘橙柑蕉藤蘿葛蔓瓜豆禾稻麥粟黍稷穀茶荊棘薪柴芳葩華蔬筍蓴蒲絮種籬",
    4: "鳥獸蟲魚禽畜龍鳳凰麟龜鶴鷺鷗雁鴻鵠燕鶯鸝鵑鳩鵲烏鴉鷹隼雕鶚雞鴨鳧鵝鴛鴦雉雀蝠鵬鸞虎豹熊羆獅象狼狐狸鹿麋猿猴猱兔馬駒驥驄牛犢羊羔犬狗豕豬貓鼠蛇蛟螭鯨鯤鯉鮒鱸鱖蝦蟹蚌螺蛙蟬蝶蜂蟻螢蛩蠶蛛羽翼翅翎毛角蹄爪鱗喙尾鳴",
    5: "宮室殿堂樓臺台閣亭軒榭廊廡院庭園苑囿宅第廬舍屋房家門戶窗牖櫳檻欄闌階墀陛棟梁柱椽檐簷甍瓦磚牆壁垣墉闕觀寺廟祠庵塔館驛店肆齋閨閤營寨壘橋井閭巷陌城郭村池帷帳簾屏榻籬座",
    6: "器物衣裳衫袍裘褐袂袖襟裾帶紳冠冕巾笠帽簪釵鈿珥珮環履鞋靴屐襪衾被枕席簟床榻簾帷帳幔屏扇鏡奩梳燈燭炬爐鼎釜杯盞樽尊壺觴觥瓢碗盤箸刀劍戈矛戟弓矢箭弩盾甲冑旗旌旆幡鼓鐘磬琴瑟箏琵琶笛簫蕭笙簧管弦車輿輪轅轍舟船楫棹槳帆檣篷纜釣鉤網竿鞭轡鞍印杖梭機杼針線絲羅綺綾紈素錦繡綢布竹筆墨紙硯書畫棋碑窗牖櫳檻欄籠卷座",
    7: "酒茶茗醪醑醴醅漿飲食飯粥羹肉膾脯蜜糖鹽油粟米糧糗金銀銅鐵玉珠寶珍璧珪璋珊瑚瑪瑙翡翠琉璃瓊瑤琛錢幣帛財果穀稻麥黍稷瓜豆蔬蓮藕桃杏梨橘梅筍蓴",
    8: "人民士夫婦男女父母子孫兄弟姊妹妻妾婿翁媼叟童兒客賓主友朋伴侶鄰僧道仙佛神鬼巫農樵漁牧商賈工匠兵卒戍旅奴婢身體軀首頭面顏臉額眉目眼眸瞳耳鼻口唇齒牙舌喉頸項肩背胸膺腹腸肝膽心肺手掌拳指臂腕肘足腳趾踵膝腿腰骨肉肌膚皮血汗淚涕髮鬢鬚髯魂魄力臣儒聖賢官將相帝王君侯師尹羽翼翅蹄爪角毛魔俗美嬌",
    9: "詩詞賦文書史經典籍篇章句字韻律禮樂易儒仁義忠孝德功名教學科第榜狀元宰相公卿侯伯王帝皇君臣官吏尹令守尉將帥師朝廷國邦政法制詔敕奏疏檄碑銘畫圖棋弈墨筆硯紙聖賢才道策士琴瑟笙簫笛鐘鼓功力世軍陣篆讀語曲武班舞唱戲俗",
    10: "一二三四五六七八九十百千萬億半雙兩單孤獨幾數群眾諸全滿寸尺丈尋常仞里步畝頃升斗斛鈞斤銖分毫釐隻片點滴層重番回度次俱皆盡悉共貫柒畹多疊列",
    11: "紅赤朱丹緋絳茜紫綠青碧翠蒼藍黃白素皓皎皤皚黑玄緇黛灰彩綵斑光影明暗輝暉耀曜照映晃朗潔清澈瑩晶淡濃鮮金銀玉珠錦華霞",
    12: "東西南北中央上下前後左右內外裏表旁側邊隅角端頂底間處所方向遠近高低深淺縱橫斜正遐邇里路途道境界巍平",
    13: "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥乾坤震巽坎離艮兌秦漢唐宋周商夏晉魏蜀吳楚齊魯燕趙韓梁越胡羌戎狄蠻夷堯舜禹湯孔孟莊老曾杜揚呂李陶",
    14: "喜怒哀樂悲歡愁恨怨思懷念憶戀慕憐愛惜畏懼怕恐驚駭憂慮煩悶慚愧恥辱榮驕傲狂癡醉醒夢情意志性感興味香芳馨臭甘甜苦酸辛鹹淡聲音響聞聽看見望視觀瞻顧盼笑啼哭泣歎嗟吟嘯歌詠慈悲心魂魄顏眉淚態寒暑冷暖炎涼溫熱知舞唱鳴戲嘗悠",
    15: "飛走行止來去歸出入升降浮沉開落吹流動靜滑融濁新舊真假虛實生滅成敗興亡得失聚散離合起坐臥眠宿遊游渡穿向從踏印護飄墜逐祈報奏拱成得藉由推擬異同乘裊破隨翻消遷泛當弄卷過化留急傳投種",
}

_ERYA_SECTION_BIT: dict[str, int] = {
    "釋親": 8,
    "釋宮": 5,
    "釋器": 6,
    "釋樂": 6,
    "釋天": 0,
    "釋地": 1,
    "釋丘": 1,
    "釋山": 1,
    "釋水": 1,
    "釋草": 3,
    "釋木": 3,
    "釋蟲": 4,
    "釋魚": 4,
    "釋鳥": 4,
    "釋獸": 4,
    "釋畜": 4,
    "釋詁": 15,
    "釋言": 15,
    "釋訓": 14,
}

# 38 Unicode CJK Unified Ideograph Kangxi semantic radical blocks (U+4E00..U+9FFF)
_KANGXI_RADICAL_RANGES: tuple[tuple[int, int, int], ...] = (
    (0x4EBB, 0x513F, 8),   # 亻人
    (0x53E3, 0x56D6, 14),  # 口
    (0x571F, 0x58EE, 1),   # 土
    (0x5973, 0x5B4F, 8),   # 女
    (0x5B80, 0x5BDF, 5),   # 宀
    (0x5C71, 0x5DB5, 1),   # 山
    (0x5DFE, 0x5E71, 6),   # 巾
    (0x5E7F, 0x5EF3, 5),   # 广
    (0x5F13, 0x5F4F, 6),   # 弓
    (0x5FC3, 0x6207, 14),  # 心忄
    (0x6208, 0x623E, 6),   # 戈
    (0x624B, 0x652D, 15),  # 手扌
    (0x65E5, 0x66FF, 0),   # 日
    (0x6708, 0x6727, 0),   # 月
    (0x6728, 0x6B1F, 3),   # 木
    (0x6C34, 0x706A, 1),   # 水氵
    (0x706B, 0x7229, 0),   # 火灬
    (0x725B, 0x72AB, 4),   # 牛
    (0x72AC, 0x7383, 4),   # 犬犭
    (0x7389, 0x74DB, 7),   # 玉王
    (0x7530, 0x758A, 1),   # 田
    (0x7592, 0x7675, 8),   # 疒
    (0x76EE, 0x77DA, 8),   # 目
    (0x77F3, 0x7939, 1),   # 石
    (0x79BE, 0x7A73, 3),   # 禾
    (0x7A74, 0x7ACB, 5),   # 穴
    (0x7AF9, 0x7C72, 6),   # 竹
    (0x7C73, 0x7CF7, 7),   # 米
    (0x7CF8, 0x7F35, 6),   # 糸糹
    (0x7F8A, 0x7FBC, 4),   # 羊
    (0x7FBD, 0x8000, 4),   # 羽
    (0x8089, 0x81E2, 8),   # 肉
    (0x821F, 0x826D, 6),   # 舟
    (0x8278, 0x864C, 3),   # 艸艹
    (0x866B, 0x883F, 4),   # 虫
    (0x8863, 0x897D, 6),   # 衣衤
    (0x8A00, 0x8C36, 9),   # 言訁
    (0x8C9D, 0x8D63, 7),   # 貝
    (0x8D70, 0x8EAA, 15),  # 走足
    (0x8ECA, 0x8F9A, 6),   # 車
    (0x8FB5, 0x9090, 15),  # 辶
    (0x9091, 0x9148, 1),   # 邑阝
    (0x9149, 0x91C5, 7),   # 酉
    (0x91D1, 0x9576, 6),   # 金钅
    (0x9580, 0x961B, 5),   # 門
    (0x961C, 0x96B5, 1),   # 阜阝
    (0x96B9, 0x96E7, 4),   # 隹
    (0x96E8, 0x9750, 0),   # 雨
    (0x9801, 0x98A7, 8),   # 頁
    (0x98DF, 0x9995, 7),   # 食飠
    (0x99AC, 0x9AA7, 4),   # 馬
    (0x9B5A, 0x9CE4, 4),   # 魚
    (0x9CE5, 0x9E74, 4),   # 鳥
    (0x9E7F, 0x9EA4, 4),   # 鹿
)


def cilin_code_to_bit(code: str) -> int | None:
    """Map all 95 HIT Tongyici Cilin Extended subcategories into the 16 classical poetry bits (`0..15`)."""
    p2, p4 = code[:2], code[:4]
    if p4 in ("Bd01", "Bd02", "Bf01", "Bf02", "Bf03", "Bf04", "Bf05", "Bf06", "Bg03", "Bg04", "Bg05", "Cb07"):
        return 0  # 天文
    if p2 == "Be" or p4 in (
        "Bd03", "Bf07", "Bg01", "Bg02", "Bg08", "Bm04", "Bn11", "Bn12", "Bn14", "Bn15",
        "Cb08", "Cb10", "Cb13", "Cb14", "Cb15", "Cb16", "Cb18", "Cb19", "Cb20", "Cb21", "Cb22", "Cb27", "Di01",
    ):
        return 1  # 地理山川
    if p2 == "Ca" or p4 in ("Ia01", "Eb24", "Eb25", "Eb28", "Eb29", "Ka10", "Ka11", "Ka12", "Ka13"):
        return 2  # 時令節氣
    if p2 in ("Bh", "Bj") or p4 in ("Bm03", "Bm09", "Cb17"):
        return 3  # 草木花果
    if p2 == "Bi" or p4 in ("Ba02", "Bk09"):
        return 4  # 鳥獸蟲魚
    if p2 == "Bn" or p4 in ("Bm05", "Bm06", "Bm07", "Cb25", "Cb26", "Cb28", "Cb29", "Hd01", "Hd02"):
        return 5  # 宮室建築
    if p2 in ("Bo", "Bp", "Bq") or p4 in (
        "Ba01", "Ba03", "Ba04", "Ba05", "Ba06", "Ba09",
        "Bb01", "Bb02", "Bb05", "Bb06", "Bc04",
        "Bm01", "Bm02", "Bm08", "Bm10", "Bm12", "Bm13", "Bm14", "Bm15",
    ):
        return 6  # 器物衣飾
    if p2 in ("Br", "Dj") or p4 in ("Ba07", "Ba08", "Bb04", "Bm16", "Dg01", "Dg02"):
        return 7  # 飲食珍寶
    if p2 in ("Aa", "Ab", "Ac", "Ad", "Af", "Ag", "Ah", "Ai", "Aj", "Ak", "Am", "An", "Bk", "Bl", "Dl") or p4 in (
        "Bc03", "Bc05", "Dh01", "Dh02"
    ):
        return 8  # 人事肢體
    if p2 in ("Ae", "Al", "Da", "Di", "Dk", "Dm", "Ee", "Ef", "Hb", "Hc", "Hg", "Hh", "Hm", "Hn"):
        return 9  # 文史官職
    if p2 in ("Dn", "Eb") or p4 in ("Bb03", "Ka01", "Ka02", "Ka03", "Ka04", "Ka05", "Ka06", "Ka07"):
        return 10  # 數目度量
    if p2 == "Ec" or p4 in ("Bg06", "Bg09", "Bm11", "Dc01", "Dc02", "Dc03"):
        return 11  # 顏色光影
    if p2 in ("Cb", "Ea", "Kb") or p4 in ("Bc01", "Bc02"):
        return 12  # 方位處所
    if p2 in ("De", "Df", "Ga", "Gb", "Gc", "Ic") or p4 in ("Bg07", "Dd01", "Dd04", "Fc04", "Fc05"):
        return 14  # 情志感官
    if code[0] in ("D", "E", "F", "H", "I", "J"):
        return 15  # 動作性狀
    return None


def _clean_duiyun_wikitext(raw_wt: str) -> list[str]:
    """Strip MediaWiki templates/headings and normalize small commas `﹐` (`U+FE50`) to `，`."""
    text = re.sub(r"\{\{[\s\S]*?\}\}", "", raw_wt)
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"-\{(.+?)\}-", r"\1", text)
    out: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip(":：").strip()
        if not line or line.startswith("==") or line.startswith("[["):
            continue
        line = line.replace("﹐", "，").replace(",", "，").replace(";", "；")
        out.append(normalize_trad_variants(line))
    return out


def _extract_parallel_clauses(para: str) -> list[tuple[str, str]]:
    """Extract parallel clause/phrase pairs `(up, down)` from a single Duiyun paragraph."""
    pairs: list[tuple[str, str]] = []
    hanzi_re = re.compile(r"^[\u3400-\u9fff]+$")

    def _explicit_dui(cl: str) -> tuple[str, str] | None:
        if "對" not in cl:
            return None
        parts = cl.split("對")
        if len(parts) == 2 and len(parts[0]) == len(parts[1]) and 1 <= len(parts[0]) <= 4:
            if hanzi_re.match(parts[0]) and hanzi_re.match(parts[1]):
                return parts[0], parts[1]
        return None

    for sent in re.split(r"[。！？]", para):
        sent = sent.strip()
        if not sent:
            continue
        if "；" in sent:
            wings = [w.strip() for w in sent.split("；") if w.strip()]
            if len(wings) == 2:
                lc_list = [c.strip() for c in wings[0].split("，") if c.strip()]
                rc_list = [c.strip() for c in wings[1].split("，") if c.strip()]
                if len(lc_list) == len(rc_list):
                    for lc, rc in zip(lc_list, rc_list):
                        d1, d2 = _explicit_dui(lc), _explicit_dui(rc)
                        if d1 and d2:
                            pairs.append(d1)
                            pairs.append(d2)
                        elif len(lc) == len(rc) and hanzi_re.match(lc) and hanzi_re.match(rc):
                            pairs.append((lc, rc))
                    continue

        clauses = [c.strip() for c in sent.split("，") if c.strip()]
        idx = 0
        while idx < len(clauses):
            cur = clauses[idx]
            cur_d = _explicit_dui(cur)
            if idx + 1 < len(clauses):
                nxt = clauses[idx + 1]
                nxt_d = _explicit_dui(nxt)
                if cur_d and nxt_d:
                    pairs.append(cur_d)
                    idx += 1
                    continue
                if cur_d and len(cur) != len(nxt):
                    pairs.append(cur_d)
                    idx += 1
                    continue
                if len(cur) == len(nxt) and hanzi_re.match(cur) and hanzi_re.match(nxt):
                    if cur_d and len(cur) == 3:
                        pairs.append(cur_d)
                        idx += 1
                        continue
                    pairs.append((cur, nxt))
                    idx += 2
                    continue
            if cur_d:
                pairs.append(cur_d)
            idx += 1
    return pairs


def load_xunmeng_split(
    xunmeng_path: Path | str = DEFAULT_XUNMENG_PATH,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], set[tuple[str, str]]]:
    """Deterministically partition `訓蒙駢句` 30 rhyme subpages into 50% train (even) & 50% blind holdout (odd).

    Returns `(train_pairs, holdout_pairs, holdout_unordered_exclusion_set)` where
    `holdout_unordered_exclusion_set` contains every full pair and aligned character pair
    from the 15 odd-indexed holdout subpages so ZERO held-out pair can ever enter dictionary building.
    """
    xm_pages = json.loads(Path(xunmeng_path).read_text(encoding="utf-8"))
    raw_train: list[tuple[str, str]] = []
    holdout: list[tuple[str, str]] = []
    seen_holdout: set[tuple[str, str]] = set()
    holdout_unordered: set[tuple[str, str]] = set()

    for idx, rk in enumerate(RHYME_30):
        raw_wt = xm_pages.get(f"訓蒙駢句/{rk}") or xm_pages.get(rk) or ""
        extracted: list[tuple[str, str]] = []
        for para in _clean_duiyun_wikitext(raw_wt):
            extracted.extend(_extract_parallel_clauses(para))

        if idx % 2 == 1:
            for u, v in extracted:
                if u != v and (u, v) not in seen_holdout:
                    seen_holdout.add((u, v))
                    holdout.append((u, v))
                holdout_unordered.add((u, v) if u <= v else (v, u))
                for cu, cv in zip(u, v):
                    if cu != cv:
                        holdout_unordered.add((cu, cv) if cu <= cv else (cv, cu))
        else:
            raw_train.extend(extracted)

    # Scrub any train pair whose unordered key collides with holdout
    clean_train = [
        (u, v)
        for (u, v) in raw_train
        if ((u, v) if u <= v else (v, u)) not in holdout_unordered
    ]
    return clean_train, holdout, holdout_unordered


def decode_sem_mask_labels(mask: int, *, simplified: bool = False) -> list[str]:
    """Convert a 16-bit `uint16` semantic mask into human-readable category names."""
    table = SEMANTIC_CLASSES_SIMP if simplified else SEMANTIC_CLASSES
    return [table[bit] for bit in range(16) if mask & (1 << bit)]


def _is_strict_predicate_slot(pos: int, L: int, coarse_ids: tuple[int, ...] | list[int]) -> bool:
    """Return True when `pos` is a core clause-level verbal predicate slot in 5-char or 7-char verse."""
    if L == 5:
        if pos in (2, 4):
            return True
        if pos == 3 and coarse_ids[2] == 2:
            return True
    elif L == 7:
        if pos in (4, 6):
            return True
        if pos in (2, 3) and coarse_ids[2] == 2 and coarse_ids[3] == 2:
            return True
        if pos == 5 and coarse_ids[4] == 2:
            return True
    return False


class ClassicalSemantics:
    """16-bit classical Chinese semantic lexicon and UPOS-guided dynamic mask pruner."""

    def __init__(
        self,
        erya_path: Path | str = DEFAULT_ERYA_PATH,
        cilin_path: Path | str = DEFAULT_CILIN_PATH,
        liweng_path: Path | str = DEFAULT_LIWENG_PATH,
        xunmeng_path: Path | str = DEFAULT_XUNMENG_PATH,
    ) -> None:
        self.erya_path = Path(erya_path)
        self.cilin_path = Path(cilin_path)
        self.liweng_path = Path(liweng_path)
        self.xunmeng_path = Path(xunmeng_path)

        self.char_mask: dict[str, int] = {}
        self.word2_masks: dict[str, int] = {}
        self.train_pairs_used: set[tuple[str, str]] = set()
        self.holdout_exclusion_count: int = 0

        self._build_lexicon()

    def _build_lexicon(self) -> None:
        locked_mask: dict[str, int] = defaultdict(int)
        for bit, chars in _CLOSED_CLASSICAL_SETS.items():
            for ch in chars:
                ch_t = normalize_trad_variants(ch)
                if bin(locked_mask[ch_t]).count("1") < 3:
                    locked_mask[ch_t] |= 1 << bit

        char_votes: dict[str, Counter[int]] = defaultdict(Counter)
        word2_votes: dict[str, Counter[int]] = defaultdict(Counter)

        # 1. Parse Wikisource《爾雅》19 chapters
        if self.erya_path.is_file():
            ey_wt = self.erya_path.read_text(encoding="utf-8")
            cur_bit: int | None = None
            for raw in ey_wt.splitlines():
                line = raw.strip()
                if line.startswith("=="):
                    clean_h = re.sub(r"[=\{}\-\s]", "", line)
                    if "四時" in clean_h or "歲" in clean_h or "月" in clean_h:
                        cur_bit = 2
                    elif "旌旂" in clean_h:
                        cur_bit = 6
                    else:
                        for key, b_idx in _ERYA_SECTION_BIT.items():
                            if key in clean_h:
                                cur_bit = b_idx
                                break
                    continue
                if cur_bit is not None and line and not line.startswith("{{") and not line.startswith("[["):
                    clean_l = re.sub(r"\{\{.+?\}\}", "", re.sub(r"-\{(.+?)\}-", r"\1", line))
                    for part in re.split(r"[。；]", clean_l):
                        segs = re.split(r"[，、：．]", part)
                        if len(segs) >= 2:
                            for seg in segs[:-1]:
                                seg_t = normalize_trad_variants(seg.strip())
                                if len(seg_t) == 2 and all("\u3400" <= c <= "\u9fff" for c in seg_t):
                                    word2_votes[seg_t][cur_bit] += 10
                                elif len(seg_t) == 1 and "\u3400" <= seg_t <= "\u9fff" and seg_t not in FUNCTION_CHARS:
                                    char_votes[seg_t][cur_bit] += 12 if cur_bit < 14 else 5

        # 2. Parse HIT Cilin Extended (gb18030 -> Canonical Traditional)
        cilin_tail_votes: dict[str, Counter[int]] = defaultdict(Counter)
        if self.cilin_path.is_file():
            raw_bytes = self.cilin_path.read_bytes()
            cilin_txt = raw_bytes.decode("gb18030", errors="ignore")
            for line in cilin_txt.splitlines():
                if len(line) <= 9 or line[7] not in ("=", "#", "@"):
                    continue
                bit = cilin_code_to_bit(line[:8])
                if bit is None:
                    continue
                seen_1char: set[str] = set()
                for word in line[9:].split():
                    wt = normalize_trad_variants(_S2T.convert(word))
                    if len(wt) == 1 and "\u3400" <= wt <= "\u9fff" and wt not in FUNCTION_CHARS:
                        if wt not in seen_1char:
                            seen_1char.add(wt)
                            char_votes[wt][bit] += 6 if bit != 15 else 4
                    elif len(wt) == 2 and all("\u3400" <= c <= "\u9fff" for c in wt):
                        word2_votes[wt][bit] += 4
                        if wt[1] not in FUNCTION_CHARS and bit != 15:
                            cilin_tail_votes[wt[1]][bit] += 1

        for ch, cnt in cilin_tail_votes.items():
            if ch not in char_votes and ch not in locked_mask:
                top_b, top_c = cnt.most_common(1)[0]
                if top_c >= 2:
                    char_votes[ch][top_b] += 5

        self.char_mask = dict(locked_mask)
        for ch, cnt in char_votes.items():
            if ch in FUNCTION_CHARS:
                continue
            if ch in self.char_mask:
                if bin(self.char_mask[ch]).count("1") == 1:
                    for b_idx, sc in cnt.most_common(2):
                        if not (self.char_mask[ch] & (1 << b_idx)) and b_idx != 15 and sc >= 12:
                            self.char_mask[ch] |= 1 << b_idx
                            break
                continue
            ranked = cnt.most_common()
            m = 1 << ranked[0][0]
            if len(ranked) > 1 and ranked[1][1] >= max(4, 0.28 * ranked[0][1]):
                m |= 1 << ranked[1][0]
            self.char_mask[ch] = m

        for w, cnt in word2_votes.items():
            ranked = cnt.most_common(2)
            m = 1 << ranked[0][0]
            if len(ranked) > 1 and ranked[1][1] >= 0.40 * ranked[0][1]:
                m |= 1 << ranked[1][0]
            self.word2_masks[w] = m

        # 3. Train-only Duiyun unknown-character coverage fill (STRICT ZERO HOLDOUT LEAKAGE!)
        holdout_unordered: set[tuple[str, str]] = set()
        train_duiyun_pairs: list[tuple[str, str]] = []

        if self.xunmeng_path.is_file():
            xm_train, _, xm_holdout_excl = load_xunmeng_split(self.xunmeng_path)
            holdout_unordered.update(xm_holdout_excl)
            train_duiyun_pairs.extend(xm_train)

        if self.liweng_path.is_file():
            lw_pages = json.loads(self.liweng_path.read_text(encoding="utf-8"))
            for rk in RHYME_30:
                raw_lw = lw_pages.get(f"笠翁對韻/{rk}") or lw_pages.get(rk) or ""
                for para in _clean_duiyun_wikitext(raw_lw):
                    train_duiyun_pairs.extend(_extract_parallel_clauses(para))

        slqm_path = EXTERNAL_DATA_DIR / "chinese-poetry" / "蒙学" / "shenglvqimeng.json"
        if slqm_path.is_file():
            slqm = json.loads(slqm_path.read_text(encoding="utf-8"))
            for vol in slqm.get("content", []):
                for chap in vol.get("content", []):
                    for para in chap.get("paragraphs", []):
                        norm_p = normalize_trad_variants(
                            str(para).replace("﹐", "，").replace(",", "，").replace(";", "；")
                        )
                        train_duiyun_pairs.extend(_extract_parallel_clauses(norm_p))

        self.holdout_exclusion_count = len(holdout_unordered)

        for u, v in train_duiyun_pairs:
            if len(u) != len(v):
                continue
            ku = (u, v) if u <= v else (v, u)
            if ku in holdout_unordered:
                continue
            for cu, cv in zip(u, v):
                if cu == cv or cu in FUNCTION_CHARS or cv in FUNCTION_CHARS:
                    continue
                k_ch = (cu, cv) if cu <= cv else (cv, cu)
                if k_ch in holdout_unordered:
                    continue
                self.train_pairs_used.add(k_ch)
                mu = self.char_mask.get(cu, 0)
                mv = self.char_mask.get(cv, 0)
                if mu and not mv:
                    self.char_mask[cv] = mu & -mu
                elif mv and not mu:
                    self.char_mask[cu] = mv & -mv

    def get_static_char_mask(self, ch: str) -> int:
        """Return static `uint16` classical semantic bitmask for a single Traditional character."""
        norm_ch = normalize_trad_variants(ch)
        if norm_ch in FUNCTION_CHARS:
            return 0
        m = self.char_mask.get(norm_ch, 0)
        if m:
            return m
        cp = ord(norm_ch)
        for lo, hi, bit in _KANGXI_RADICAL_RANGES:
            if lo <= cp <= hi:
                return 1 << bit
        return SEM_BIT_ACTION_STATE

    def compute_line_sem_masks(
        self,
        norm_text: str,
        upos_res: UposTagResult,
    ) -> tuple[int, ...]:
        """Compute dynamically UPOS-pruned `uint16` semantic bitmasks for a verse line (§5.1.3)."""
        L = len(norm_text)
        if L == 0:
            return ()
        if L <= 2:
            out_short = [self.get_static_char_mask(c) for c in norm_text]
            if L == 2:
                wm = self.word2_masks.get(norm_text, 0)
                if wm:
                    wp = wm & -wm
                    for p in (0, 1):
                        if out_short[p] and bin(out_short[p]).count("1") < 3:
                            out_short[p] |= wp
            for p, cid in enumerate(upos_res.coarse_upos[:L]):
                if cid == 3 and out_short[p]:
                    out_short[p] |= SEM_BIT_ACTION_STATE
            return tuple(int(x) & 0xFFFF for x in out_short)

        fine_tags = upos_res.fine_tags
        base_tags = upos_res.base_tags
        coarse_ids = upos_res.coarse_upos

        # Extract raw morphological B-/I- spans
        bi_spans: list[tuple[int, int]] = []
        idx = 0
        while idx < L:
            if idx + 1 < L and fine_tags[idx + 1].startswith("I-"):
                end = idx + 1
                while end < L and fine_tags[end].startswith("I-"):
                    end += 1
                bi_spans.append((idx, end))
                idx = end
            else:
                bi_spans.append((idx, idx + 1))
                idx += 1

        frame_markers, nominalized_slots = detect_prepositional_frame_slots(norm_text)
        out = [0] * L
        for s, e in bi_spans:
            w = norm_text[s:e]
            w_mask = self.word2_masks.get(w, 0) if (e - s == 2) else 0
            if (e - s == 2) and not w_mask:
                w_mask = self.get_static_char_mask(norm_text[e - 1])

            for pos in range(s, e):
                ch = norm_text[pos]
                bf = base_tags[pos]
                coarse = coarse_ids[pos]

                if pos in frame_markers:
                    # Prepositional frame marker (`以`, `除`, `將`, `為`): strip spurious concrete noun senses (e.g. `除`=palace steps)
                    out[pos] = 0
                    continue

                if coarse in FUNCTION_UPOS_IDS or ch in FUNCTION_CHARS:
                    out[pos] = 0
                    continue

                m = self.get_static_char_mask(ch)

                if pos in nominalized_slots:
                    # Slot nominalization inside prepositional frame (e.g. `高人以【飲】為忙事` vs `浮世除【詩】盡強名`):
                    # preserve nominal semantic bits (`飲食` on `飲`, `顏色` on `綠`) even when surface UPOS is VERB/ADJ!
                    if ch in "飲酒茶茗酌醉杯觴樽":
                        m |= SEM_BIT_FOOD_GEM | SEM_BIT_LIT_OFFICE
                    elif ch in "詩書琴棋畫歌賦詞文墨":
                        m |= SEM_BIT_LIT_OFFICE
                    out[pos] = m & 0xFFFF
                    continue

                if coarse == 1:  # PROPN
                    if "NameType=Geo" in bf or "NameType=Nat" in bf or "Case=Loc" in bf:
                        m = SEM_BIT_GEOGRAPHY | SEM_BIT_STEM_PROPER
                    elif "NameType=Prs" in bf or "NameType=Sur" in bf or "NameType=Giv" in bf:
                        m = SEM_BIT_HUMAN_BODY | SEM_BIT_STEM_PROPER
                    else:
                        m = (m & ~SEM_BIT_ACTION_STATE) | SEM_BIT_STEM_PROPER
                elif coarse == 5 or ch in _NUMERAL_CHARS:  # NUM
                    m = (m & ~SEM_BIT_ACTION_STATE) | SEM_BIT_NUMBER_MEAS
                elif coarse == 3:  # ADJ (attributive & predicative stative adjectives, e.g. `白雲`, `明/暗`, `易/難`, `穩`, `羞`)
                    attr_keep = (
                        SEM_BIT_COLOR_LIGHT
                        | SEM_BIT_NUMBER_MEAS
                        | SEM_BIT_DIRECTION_LOC
                        | SEM_BIT_SEASON_TIME
                        | SEM_BIT_EMOTION_SENSE
                        | SEM_BIT_ACTION_STATE
                    )
                    m = (m & attr_keep) | SEM_BIT_ACTION_STATE
                elif coarse == 2:  # VERB (dynamic / causative predicates)
                    if _is_strict_predicate_slot(pos, L, coarse_ids):
                        # Core predicate verb (e.g. "潭影空人心" 空@pos2): prune nominal sky/geography bits!
                        m = (m & ~NOMINAL_SEM_MASK) | SEM_BIT_ACTION_STATE
                    else:
                        if bin(m).count("1") < 3:
                            m |= SEM_BIT_ACTION_STATE
                elif coarse == 4:  # ADV
                    if "AdvType=Tim" in bf:
                        m = SEM_BIT_SEASON_TIME | SEM_BIT_ACTION_STATE
                    else:
                        m = (m & ~NOMINAL_SEM_MASK) | SEM_BIT_ACTION_STATE
                else:  # NOUN / OTHER content
                    if "NounType=Clf" in bf:
                        m = SEM_BIT_NUMBER_MEAS
                    elif w_mask and bin(m).count("1") < 3:
                        m |= w_mask & -w_mask

                out[pos] = m & 0xFFFF

        # Post-numeral classifier / measure slot (e.g. 一葉 / 三通, 三千管 / 十六雙)
        for pos in range(1, L):
            if (
                norm_text[pos - 1] in _NUMERAL_CHARS
                and norm_text[pos] not in _NUMERAL_CHARS
                and norm_text[pos] not in FUNCTION_CHARS
            ):
                if out[pos] and bin(out[pos]).count("1") < 3:
                    out[pos] |= SEM_BIT_NUMBER_MEAS

        # Pre-predicate adverbial slot before clause-final verb/stative-adj (e.g. 野橋霜正滑 / 江路雪初融)
        if L >= 4 and coarse_ids[L - 1] in (2, 3) and norm_text[L - 2] in _PRE_VERB_ADVERBS:
            out[L - 2] |= SEM_BIT_ACTION_STATE

        # Reduplication AA (e.g. 淡淡 / 濛濛 / 蕭蕭) -> stative descriptor
        for idx_c in range(L - 1):
            if norm_text[idx_c] == norm_text[idx_c + 1] and norm_text[idx_c] not in FUNCTION_CHARS:
                out[idx_c] = (out[idx_c] & ~NOMINAL_SEM_MASK) | SEM_BIT_ACTION_STATE
                out[idx_c + 1] = (out[idx_c + 1] & ~NOMINAL_SEM_MASK) | SEM_BIT_ACTION_STATE

        # Pure Lianmian words: unify character-level semantic masks across the indivisible disyllable
        attr_sem_keep = (
            SEM_BIT_COLOR_LIGHT
            | SEM_BIT_NUMBER_MEAS
            | SEM_BIT_DIRECTION_LOC
            | SEM_BIT_SEASON_TIME
            | SEM_BIT_EMOTION_SENSE
            | SEM_BIT_ACTION_STATE
        )
        for ls, le in _find_lianmian_spans(norm_text):
            w_lm = norm_text[ls:le]
            wm_lm = self.word2_masks.get(w_lm, 0)
            c_lm = coarse_ids[ls]
            if c_lm == 0:
                nom_union = (wm_lm & NOMINAL_SEM_MASK) or ((out[ls] | out[ls + 1]) & NOMINAL_SEM_MASK)
                if w_lm == "須臾":
                    nom_union = SEM_BIT_SEASON_TIME
                if nom_union:
                    out[ls] = out[ls + 1] = nom_union
            elif c_lm == 2:
                emo = (wm_lm | out[ls]) & SEM_BIT_EMOTION_SENSE
                out[ls] = out[ls + 1] = emo | SEM_BIT_ACTION_STATE
            elif c_lm == 3:
                uni_adj = ((wm_lm | out[ls] | out[ls + 1]) & attr_sem_keep) | SEM_BIT_ACTION_STATE
                out[ls] = out[ls + 1] = uni_adj

        # Disyllabic word-context pruning of spurious Astronomy / Stem-Proper bits on secular nouns
        raw_wspans = upos_res.word_spans if upos_res.word_spans else tuple((i, i + 1) for i in range(L))
        lex_spans = resolve_lexical_word_spans(L, raw_wspans, coarse_ids)
        pos_to_word: list[str] = [norm_text[i] for i in range(L)]
        pos_to_partners: list[set[str]] = [set() for _ in range(L)]
        for ws, we in lex_spans:
            if 0 <= ws < we <= L:
                w_sub = norm_text[ws:we]
                for k in range(ws, we):
                    pos_to_word[k] = w_sub
                    pos_to_partners[k] = {norm_text[j] for j in range(ws, we) if j != k}

        has_star_river_ctx = any(( norm_text[k] in _STAR_RIVER_CONTEXT_CHARS and k != idx_n ) for idx_n in (-1,) for k in range(L))

        for pos in range(L):
            m = out[pos]
            if m == 0:
                continue
            ch = norm_text[pos]
            c_id = coarse_ids[pos]
            w_cur = pos_to_word[pos]
            partners = pos_to_partners[pos]
            left_bi = norm_text[pos - 1 : pos + 1] if pos > 0 else ""
            right_bi = norm_text[pos : pos + 2] if pos + 1 < L else ""

            if w_cur == "司馬" and c_id == 0:
                out[pos] = SEM_BIT_HUMAN_BODY | SEM_BIT_LIT_OFFICE
                continue
            if ch == "騎" and c_id == 0:
                out[pos] = SEM_BIT_FAUNA | SEM_BIT_HUMAN_BODY
                continue
            if ch == "禪" and (w_cur in _MONASTIC_CHAN_WORDS or left_bi in _MONASTIC_CHAN_WORDS or right_bi in _MONASTIC_CHAN_WORDS):
                out[pos] = SEM_BIT_HUMAN_BODY | SEM_BIT_LIT_OFFICE
                continue

            if ch == "牛" and (m & SEM_BIT_ASTRONOMY):
                in_astro_word = (
                    w_cur in _NIU_ASTRONOMY_WORDS
                    or left_bi in _NIU_ASTRONOMY_WORDS
                    or right_bi in _NIU_ASTRONOMY_WORDS
                )
                in_secular_word = bool(partners & _NIU_SECULAR_PARTNERS)
                other_star_ctx = any(norm_text[k] in _STAR_RIVER_CONTEXT_CHARS for k in range(L) if k != pos)
                if in_astro_word:
                    if w_cur in _NIU_PURE_STAR_WORDS or left_bi in _NIU_PURE_STAR_WORDS or right_bi in _NIU_PURE_STAR_WORDS:
                        m = (m & ~SEM_BIT_FAUNA) | SEM_BIT_ASTRONOMY
                elif in_secular_word or not other_star_ctx:
                    m = (m & ~SEM_BIT_ASTRONOMY) | (SEM_BIT_FAUNA if c_id in (0, 1) else 0)
                out[pos] = m

            elif ch == "斗" and (m & SEM_BIT_ASTRONOMY):
                preceded_by_num = pos > 0 and (norm_text[pos - 1] in _NUMERAL_CHARS or coarse_ids[pos - 1] == 5)
                in_secular_dou = preceded_by_num or w_cur in _DOU_SECULAR_WORDS
                if in_secular_dou:
                    # Keep astronomy only if `玉斗` is explicitly used as Big Dipper metaphor alongside star/river words
                    is_yudou_star = (
                        w_cur == "玉斗"
                        and not preceded_by_num
                        and any(norm_text[k] in _STAR_RIVER_CONTEXT_CHARS for k in range(L) if k != pos)
                    )
                    if not is_yudou_star:
                        m = (m & ~SEM_BIT_ASTRONOMY) | SEM_BIT_NUMBER_MEAS
                        if w_cur in _DOU_ARTIFACT_WORDS:
                            m |= SEM_BIT_ARTIFACT
                        out[pos] = m

            elif ch in "馬龍虎" and c_id == 0 and (m & (SEM_BIT_ASTRONOMY | SEM_BIT_STEM_PROPER)):
                keep_celestial = (
                    (ch == "馬" and w_cur in ("天馬", "午馬"))
                    or (
                        ch in "龍虎"
                        and w_cur in ("青龍", "蒼龍", "白虎", "寅虎", "辰龍")
                        and has_star_river_ctx
                    )
                )
                if not keep_celestial:
                    m = (m & ~(SEM_BIT_ASTRONOMY | SEM_BIT_STEM_PROPER)) | SEM_BIT_FAUNA
                    out[pos] = m

            elif ch == "女" and (m & SEM_BIT_ASTRONOMY):
                if not (
                    w_cur in _NV_ASTRONOMY_WORDS
                    or left_bi in _NV_ASTRONOMY_WORDS
                    or right_bi in _NV_ASTRONOMY_WORDS
                ):
                    out[pos] = (m & ~SEM_BIT_ASTRONOMY) | (SEM_BIT_HUMAN_BODY if c_id in (0, 1) else 0)

            elif ch == "燕" and c_id == 0 and (m & SEM_BIT_STEM_PROPER):
                if partners & _YAN_FAUNA_PARTNERS:
                    out[pos] = (m & ~SEM_BIT_STEM_PROPER) | SEM_BIT_FAUNA

            elif ch == "甲" and c_id == 0 and (m & SEM_BIT_STEM_PROPER):
                if partners & _JIA_ARTIFACT_PARTNERS:
                    out[pos] = (m & ~SEM_BIT_STEM_PROPER) | SEM_BIT_ARTIFACT

            elif ch in "李杜" and c_id == 0 and (m & SEM_BIT_STEM_PROPER):
                if (partners & _FLORA_CONTEXT_PARTNERS) or w_cur in ("杜鵑", "杜宇"):
                    keep_bit = SEM_BIT_FAUNA if w_cur in ("杜鵑", "杜宇") else SEM_BIT_FLORA
                    out[pos] = (m & ~SEM_BIT_STEM_PROPER) | keep_bit

            elif ch == "老" and c_id != 1 and (m & SEM_BIT_STEM_PROPER):
                if not (
                    w_cur in _DAOIST_LAO_WORDS
                    or left_bi in _DAOIST_LAO_WORDS
                    or right_bi in _DAOIST_LAO_WORDS
                ):
                    m &= ~SEM_BIT_STEM_PROPER
                    if c_id == 0 or w_cur in _ELDER_LAO_WORDS or left_bi in _ELDER_LAO_WORDS or right_bi in _ELDER_LAO_WORDS:
                        m |= SEM_BIT_HUMAN_BODY
                    out[pos] = m or SEM_BIT_ACTION_STATE

        return tuple(int(x) & 0xFFFF for x in out)

    def evaluate_xunmeng_blind_lift(
        self,
        upos_tagger: ClassicalUposTagger,
        *,
        seed: int = 42,
        num_trials: int = 50,
    ) -> dict[str, Any]:
        """Evaluate Go/No-Go #2(b) (§6.2) Contrastive Lift on strictly held-out 50% `訓蒙駢句` pairs.

        Verifies zero unordered-pair overlap between `self.train_pairs_used` and the held-out
        odd-page pairs, then computes `positive_hit_rate - freq_matched_random_hit_rate` across
        syntactically aligned content character pairs in the blind holdout split.
        """
        duiyun_json = DATASETS_DIR / "duiyun_tables.json"
        if duiyun_json.is_file():
            tables = json.loads(duiyun_json.read_text(encoding="utf-8"))
            holdout_pairs = [(str(x["up"]), str(x["down"])) for x in tables["xunmeng_holdout_pairs"]]
        else:
            _, holdout_pairs, _ = load_xunmeng_split(self.xunmeng_path)

        # Verify ZERO leakage of held-out pairs into train_pairs_used
        holdout_char_keys: set[tuple[str, str]] = set()
        for u, v in holdout_pairs:
            for cu, cv in zip(u, v):
                if cu != cv:
                    holdout_char_keys.add((cu, cv) if cu <= cv else (cv, cu))
        leaked_keys = self.train_pairs_used & holdout_char_keys
        assert len(leaked_keys) == 0, f"Detected holdout leakage into semantic lexicon: {len(leaked_keys)} pairs!"

        aligned_pairs: list[tuple[str, str, int, int]] = []
        raw_all_pairs: list[tuple[str, str, int, int]] = []

        for u, v in holdout_pairs:
            if len(u) != len(v):
                continue
            upos_u = upos_tagger.tag_line(u)
            upos_v = upos_tagger.tag_line(v)
            masks_u = self.compute_line_sem_masks(u, upos_u)
            masks_v = self.compute_line_sem_masks(v, upos_v)

            for cu, cv, mu, mv, cid_u, cid_v in zip(u, v, masks_u, masks_v, upos_u.coarse_upos, upos_v.coarse_upos):
                if cu == cv or cu in FUNCTION_CHARS or cv in FUNCTION_CHARS or mu == 0 or mv == 0:
                    continue
                raw_all_pairs.append((cu, cv, mu, mv))
                # Syntactically parallel content word pairs (excluding cross-POS wide-couplet slots)
                if cid_u == cid_v or ({cid_u, cid_v} <= {0, 1}):
                    aligned_pairs.append((cu, cv, mu, mv))

        def _calc_lift(pairs: list[tuple[str, str, int, int]]) -> tuple[float, float, float]:
            n = len(pairs)
            if n == 0:
                return 0.0, 0.0, 0.0
            pos_hits = sum(1 for _, _, mu, mv in pairs if (mu & mv) != 0)
            pos_rate = pos_hits / n
            rng = random.Random(seed)
            m_left = [p[2] for p in pairs]
            m_right = [p[3] for p in pairs]
            rand_rates: list[float] = []
            for _ in range(num_trials):
                shuffled_r = m_right[:]
                rng.shuffle(shuffled_r)
                rh = sum(1 for ml, mr in zip(m_left, shuffled_r) if (ml & mr) != 0)
                rand_rates.append(rh / n)
            rand_rate = sum(rand_rates) / len(rand_rates)
            return pos_rate, rand_rate, pos_rate - rand_rate

        pos_rate, rand_rate, lift = _calc_lift(aligned_pairs)
        raw_pos, raw_rand, raw_lift = _calc_lift(raw_all_pairs)

        return {
            "holdout_clause_pairs": len(holdout_pairs),
            "leaked_pair_count": len(leaked_keys),
            "evaluated_char_pairs": len(aligned_pairs),
            "positive_hit_rate": pos_rate,
            "freq_matched_random_hit_rate": rand_rate,
            "contrastive_lift": lift,
            "raw_all_positions_count": len(raw_all_pairs),
            "raw_all_positive_hit_rate": raw_pos,
            "raw_all_random_hit_rate": raw_rand,
            "raw_all_lift": raw_lift,
        }
