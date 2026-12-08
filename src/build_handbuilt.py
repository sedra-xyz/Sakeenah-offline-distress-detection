"""Hand-built Sakeenah data sets (DRAFT, written by Claude for the team to review and relabel).

Writes four CSV files to data/handbuilt/:
  yesno_set.csv              training: yes / no confirmations, English + Gulf + Levantine Arabic
  arabic_distress_train.csv  training: short Arabic distress utterances with a symptom group
  arabic_symptom_test.csv    test only: every Kaggle test sentence translated into Gulf and Levantine
  sakeenah_test.csv          test only: 300 realistic utterances, 60 per Task 1 label, with hard cases

Dialect tags: en, gulf, lev, msa. Context tags: help_q = Sakeenah just asked "Do you need help?",
open = no pending question.
"""
import csv
import itertools
import random
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "data" / "handbuilt"
random.seed(7)


def write(name, header, rows):
    with open(HERE / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(name, len(rows))


# ---------------------------------------------------------------- yes / no (training)
EN_YES = ["yes", "yeah", "yep", "yup", "yes please", "sure", "of course", "ok", "okay yes", "alright",
          "yes i do", "i do", "yes i need help", "yes help me", "absolutely", "definitely", "correct",
          "that is right", "uh huh", "mm hmm", "yes call them", "call my group leader", "yes call someone",
          "yes send someone", "i think so", "yes i need someone", "go ahead", "please do", "yes hurry",
          "yes quickly", "yes please call", "yes i am sure", "i need help", "yeah please", "please call my son",
          "yes tell the supervisor", "yes i want help", "yes send help", "yes call the campaign", "please yes"]
EN_YES_TAIL = ["", " please", " thank you", " now", " quickly", " thanks"]
EN_NO = ["no", "nope", "nah", "no thanks", "no thank you", "i am fine", "i'm fine", "i'm okay", "i'm ok",
         "not now", "no i'm fine", "i'm good", "no need", "don't call", "don't call anyone", "no i'm alright",
         "i'm alright", "it's okay", "no it's fine", "never mind", "i don't need help", "i don't need anything",
         "i'm doing well", "everything is fine", "all good", "stop", "cancel", "no don't", "i feel fine",
         "i'm feeling better", "not really", "no no", "false alarm", "i'm fine now", "no worries",
         "no i was just talking", "leave it", "no need to call", "i am ok thank you", "nothing is wrong"]
EN_NO_TAIL = ["", " thanks", " thank you", " really", " dear"]
AR_YES = [("إيه", "gulf"), ("ايوه", "gulf"), ("إي", "lev"), ("ايوا", "lev"), ("نعم", "msa"), ("اي والله", "lev"),
          ("إيه الله يخليك", "gulf"), ("طيب", "gulf"), ("تمام إيه", "gulf"), ("أكيد", "lev"), ("أكيد الله يخليك", "lev"),
          ("إيه أحتاج مساعدة", "gulf"), ("إي بدي مساعدة", "lev"), ("إيه كلمهم", "gulf"), ("إي احكي معهن", "lev"),
          ("اتصل فيهم", "gulf"), ("اتصلي على المرشد", "lev"), ("إيه بسرعة", "gulf"), ("إي بسرعة", "lev"), ("يب", "gulf"),
          ("ايوه لو سمحت", "gulf"), ("إيه أبي أحد يجيني", "gulf"), ("إي بدي حدا", "lev"), ("صح", "gulf"), ("مضبوط", "lev"),
          ("إيه نادهم", "gulf"), ("خلاص إيه", "gulf"), ("الله يخليك إيه", "lev"), ("بدي مساعدة", "lev"), ("أبي مساعدة", "gulf"),
          ("نعم من فضلك", "msa"), ("ايوه يا ريت", "gulf"), ("يا ريت", "lev"), ("ياليت", "gulf"), ("إيه كلم ولدي", "gulf"),
          ("إي خبري المشرف", "lev"), ("إيه علم الحملة", "gulf"), ("إي ابعتولي حدا", "lev"), ("أيوه ابي احد", "gulf"), ("اكيد يعني", "lev")]
AR_YES_TAIL = ["", " الله يخليك", " لو سمحت", " بسرعة", " يا ريت", " الله يجزاك خير"]
AR_NO = [("لا", "gulf"), ("لا شكراً", "lev"), ("لا مشكور", "gulf"), ("لا الحمد لله", "gulf"), ("أنا بخير", "msa"),
         ("أنا زين", "gulf"), ("أنا منيح", "lev"), ("أنا تمام", "gulf"), ("لا ما أحتاج", "gulf"), ("لا ما بدي شي", "lev"),
         ("ما أبي شي", "gulf"), ("لا لا", "gulf"), ("خلاص ما في شي", "lev"), ("ما في داعي", "lev"), ("لا تتصل", "gulf"),
         ("لا تتصلي بحدا", "lev"), ("لا تكلم أحد", "gulf"), ("الحمد لله بخير", "gulf"), ("تمام الحمد لله", "lev"),
         ("كله تمام", "gulf"), ("كلشي منيح", "lev"), ("مو لازم", "gulf"), ("مش لازم", "lev"), ("بعدين", "gulf"),
         ("مش هلق", "lev"), ("مو الحين", "gulf"), ("لا ما فيني شي", "gulf"), ("ما فيني شي", "lev"), ("أنا مرتاح", "lev"),
         ("صرت أحسن", "lev"), ("لا يا ولدي أنا بخير", "gulf"), ("لا كنت أسولف بس", "gulf"), ("لا كنت عم إحكي بس", "lev"),
         ("ما يحتاج", "gulf"), ("لا أبداً", "msa"), ("ولا شي", "lev"), ("لا خلاص", "gulf"), ("لا انا مبسوط", "lev"),
         ("لا تشيل هم", "gulf"), ("لا تعتل هم", "lev")]
AR_NO_TAIL = ["", " الحمد لله", " مشكور", " شكراً", " يعطيك العافية"]


def compose(cores, tails, n, lang_of):
    combos = [(c, t) for c, t in itertools.product(cores, tails)]
    random.shuffle(combos)
    out, seen = [], set()
    for c in cores:                       # every core phrase once, as written
        out.append((c[0] if isinstance(c, tuple) else c, lang_of(c)))
        seen.add(out[-1][0])
    for c, t in combos:
        txt = (c[0] if isinstance(c, tuple) else c) + t
        if txt not in seen and len(out) < n:
            out.append((txt, lang_of(c)))
            seen.add(txt)
    return out


yes_no_rows = []
for cores, tails, lab in [(EN_YES, EN_YES_TAIL, "yes"), (EN_NO, EN_NO_TAIL, "no")]:
    for txt, d in compose(cores, tails, 100, lambda c: "en"):
        yes_no_rows.append((txt, lab, "en", d))
for cores, tails, lab in [(AR_YES, AR_YES_TAIL, "yes"), (AR_NO, AR_NO_TAIL, "no")]:
    for txt, d in compose(cores, tails, 100, lambda c: c[1]):
        yes_no_rows.append((txt, lab, "ar", d))
write("yesno_set.csv", ["text", "label", "lang", "dialect"], yes_no_rows)

# ---------------------------------------------------------------- Arabic distress (training)
AR_DISTRESS = {
    "Breathing difficulty": [
        "ما أقدر أتنفس", "مش قادر اتنفس", "نفسي ضايق", "صدري ضايق ما أقدر آخذ نفس", "عندي كحة ما تبي توقف",
        "عم بسعل من امبارح", "أحس إني بختنق", "حاسس حالي عم إختنق", "الحر كاتم على نفسي", "نفسي مقطوع من المشي",
        "كل ما أمشي شوي ينقطع نفسي", "عندي ربو وما معي البخاخ", "ما لقيت البخاخ ونفسي ضايق", "فيني كحة ناشفة",
        "بلغم وكحة من يومين", "كحتي فيها دم", "صدري يصفر لما أتنفس", "ما في هوا نفسي عم يروح", "النفس ثقيل علي",
        "ما عاد فيني آخد نفس", "الزحمة خانقتني ما أقدر أتنفس", "أحس صدري مسكر", "الكحة تعبتني ما نمت",
        "سعلة قوية عم تقطعلي نفسي", "ألهث وما أقدر أكمل"],
    "Chest or heart pain": [
        "صدري يعورني", "في وجع بصدري", "قلبي يعورني", "قلبي عم يوجعني", "ألم في صدري ينزل على يدي اليسار",
        "وجع بصدري ماسك لإيدي الشمال", "قلبي يدق بسرعة", "قلبي عم يدق كتير", "أحس بضغط على صدري", "في تقل على صدري",
        "قلبي مو مرتاح", "قلبي مش منيح اليوم", "ألم شديد في الصدر", "نغزة بقلبي", "وخز في قلبي", "أحس قلبي بيوقف",
        "حاسس قلبي رح يوقف", "عندي القلب وأحس بألم", "صدري يحرقني من داخل", "في حرقة بنص صدري", "قلبي يرفرف",
        "أحس بألم بين كتوفي وصدري", "صار معي خفقان", "أحس بعصرة في قلبي", "قلبي تعبان"],
    "Dizziness or weakness": [
        "راسي يدوخ", "دايخ", "دايخة", "حاسس بدوخة", "الدنيا تدور فيني", "الدنيا عم تلف فيي", "تعبان مرة",
        "تعبان كتير", "ما فيني حيل", "ما عندي طاقة", "ما أقدر أوقف", "رجولي ما تشيلني", "إجريي مش حاملتني",
        "حاسس حالي رح يغمى علي", "بيغمى علي", "أحس إني بطيح", "رح وقع", "جسمي مرتخي", "مالي حيل أمشي",
        "الشمس دوختني", "من الحر دايخ", "عيوني تزغلل وراسي يدور", "أحس ببرد ورجفة", "عم برجف من البرد",
        "سكري نازل وأحس بدوخة", "ما أكلت ودايخ"],
    "Headache": [
        "راسي يعورني", "راسي عم يوجعني", "عندي صداع", "صداع قوي", "الصداع ذابحني", "الصداع قاتلني", "راسي بينفجر",
        "راسي بيطق", "وجع راس من الشمس", "عندي شقيقة", "راسي ثقيل", "في وجع ورا راسي", "جبهتي تعورني",
        "صداعي ما راح من الصبح", "الصداع ما بيروح بالحبوب", "راسي يضرب", "راسي عم ينبض", "ألم قوي في راسي",
        "فيني صداع من الحر", "وجع راس كتير", "راسي يعورني وأحس بغثيان", "صداع وعيوني توجعني"],
    "Stomach pain": [
        "بطني يعورني", "بطني عم يوجعني", "مغص", "عندي مغص قوي", "معدتي توجعني", "فيني إسهال", "عندي إسهال من امبارح",
        "أحس بغثيان", "بدي إستفرغ", "استفرغت مرتين", "بطني منفوخ", "حرقة في معدتي", "ألم في بطني من الأكل",
        "الأكل ما ناسبني وبطني يعورني", "تسممت من الأكل", "مغص وإسهال", "بطني يقطعني", "في وجع بخاصرتي",
        "ألم في جنبي اليمين", "ما أقدر آكل بطني يعورني", "معدتي مقلوبة", "أحس بوجع من داخل"],
    "Pain or injury": [
        "رجلي تعورني", "إجري عم توجعني", "ركبتي تعورني", "ظهري يعورني", "ضهري عم يوجعني", "طحت وتعورت",
        "وقعت وانجرحت", "رجولي متورمة من المشي", "إجريي منفخين", "عندي بثور في رجلي من المشي", "عندي فقاعات بإجري",
        "انجرحت في يدي", "إيدي عم تنزف", "الجرح ينزف", "لويت رجلي", "رقبتي توجعني", "كتفي يعورني",
        "ما أقدر أمشي من الألم", "مفاصلي تعورني", "وجع بالمفاصل", "أحد دعسني في الزحمة",
        "انداسيت بالزحمة وإجري بتوجعني", "انحرقت رجلي من الأرض الحارة", "كعبي يعورني", "عظامي توجعني"],
    "Other": [
        "عيوني تحرقني", "ما أشوف زين", "نظري مو واضح", "عيني تؤلمني", "أذني تعورني", "داني بتوجعني",
        "جلدي محمر من الشمس", "عندي حروق شمس", "جلدي يحكني", "طلع لي طفح", "حرارتي مرتفعة", "عندي حرارة",
        "فيني سخونة", "حاسس بسخونة", "خايف ومتوتر وايد", "أنا مخنوق ومتضايق", "ضايع وخايف", "ما أحس بخير",
        "مو زين", "مش منيح", "أحس إني مريض", "تعبان نفسياً", "سناني تعورني", "ضرسي يوجعني", "حلقي يعورني"],
}
LEV_MARKERS = ["عم ", "مش", "بدي", "إجر", "إيد", "هلق", "حدا", "كتير", "فيي", "داني", "ضهر", "رح ", "حاسس حالي"]
ard = []
for g, utts in AR_DISTRESS.items():
    for u in utts:
        d = "lev" if any(m in u for m in LEV_MARKERS) else "gulf"
        ard.append((u, g, "ar", d))
write("arabic_distress_train.csv", ["text", "group", "lang", "dialect"], ard)

# ---------------------------------------------------------------- Arabic symptom test (test only)
# One row per Kaggle test sentence: (English source, Gulf translation, Levantine translation).
AR_SYMPTOM_TEST = [
    ("i cant stop coughing", "ما أقدر أوقف الكحة", "مش عم بقدر وقف السعلة"),
    ("i feel a tightness in my chest", "أحس بضيقة في صدري", "حاسس بضيقة بصدري"),
    ("i feel like ive always got something in my throat", "أحس دايم إن فيه شي عالق في حلقي", "دايماً حاسس في شي علقان بزلعومي"),
    ("i feel that its hard to breath for me specially after running or making any effort", "أحس إن التنفس صعب علي خصوصاً بعد الركض أو أي مجهود", "بحس النفس صعب عليّ خصوصاً بعد ما أركض أو أعمل أي مجهود"),
    ("i have a cold and it makes me cough alot", "فيني زكام ويخليني أكح وايد", "معي رشح وعم يخليني أسعل كتير"),
    ("i usually have a bad cough when i get flu", "عادةً تجيني كحة قوية لما تجيني الإنفلونزا", "عادةً بتجيني سعلة قوية لما بصير معي انفلونزا"),
    ("ive had this cough for two weeks", "لي أسبوعين وأنا أكح", "صرلي جمعتين عم بسعل"),
    ("when i walk its hard to breath", "لما أمشي يصعب علي التنفس", "لما بمشي بصير النفس صعب"),
    ("i cannot bear this squeezing sensation i have in my chest", "ما أتحمل هالعصرة اللي في صدري", "مش قادر أتحمل هالعصرة اللي بصدري"),
    ("i feel increased heart rate with prick", "قلبي يدق بسرعة ومعه وخز", "قلبي عم يدق بسرعة ومعه نغزة"),
    ("it feels like my heart is going to leap out of my body it hurts", "أحس قلبي بيطلع من مكانه ويعورني", "حاسس قلبي رح يطلع من مكانه وعم يوجعني"),
    ("my heart hurts while im sad why", "قلبي يعورني لما أكون زعلان ليش", "قلبي بيوجعني لما بكون زعلان ليش"),
    ("i feel cold", "أحس ببرد", "حاسس بالبرد"),
    ("i feel cold when the night comes", "أحس ببرد لما يجي الليل", "بحس بالبرد لما بيجي الليل"),
    ("i feel dizzy after severe diarrhea", "أحس بدوخة بعد إسهال قوي", "حاسس بدوخة بعد إسهال قوي"),
    ("i was travelling by ship and i feel dizzy", "كنت مسافر بالباخرة وأحس بدوخة", "كنت مسافر بالباخرة وحاسس بدوخة"),
    ("my body feels weak although i eat a lot why", "جسمي ضعيف مع إني آكل وايد ليش", "جسمي ضعيف مع إني باكل كتير ليش"),
    ("my head gets dizzy when i try to get up", "راسي يدوخ لما أقوم", "راسي بيدوخ لما بوقف"),
    ("when i go to sleep i am feeling cold", "لما أنام أحس ببرد", "لما بنام بحس بالبرد"),
    ("when i go to stand my head starts swirling", "لما أوقف راسي يدور", "لما بوقف راسي بلّش يلف"),
    ("when i tried to be warm and wear more clothes i found that i was still cold", "لبست ملابس زيادة عشان أدفى وبعدني بردان", "لبست أواعي زيادة لحتى أدفى وبعدني بردان"),
    ("when im awake in the morning i feel strange and have vertigo", "لما أصحى الصبح أحس بشي غريب ودوخة", "لما بفيق الصبح بحس حالي غريب وفي دوخة"),
    ("i feel a sharp pain in my head when i think too hard", "يجيني ألم حاد في راسي لما أفكر وايد", "بيجيني وجع حاد براسي لما بفكر كتير"),
    ("i feel head ache", "راسي يعورني", "راسي عم يوجعني"),
    ("my head hurts in the back and the pain lasts all day", "راسي يعورني من ورا والألم يقعد طول اليوم", "راسي بيوجعني من ورا والوجع بضل طول النهار"),
    ("my head hurts when im doing this", "راسي يعورني لما أسوي كذا", "راسي بيوجعني لما بعمل هيك"),
    ("chronic disease of hair follicles and sebaceous glands", "عندي مرض مزمن في بصيلات الشعر والغدد الدهنية", "عندي مرض مزمن ببصيلات الشعر والغدد الدهنية"),
    ("i cant ride my car at night because i have blurry vision", "ما أقدر أسوق بالليل لأن نظري مغبش", "ما بقدر سوق بالليل لأنو نظري مغبّش"),
    ("i feel sad like hurt or pain", "أحس بحزن كأنه ألم", "حاسس بحزن متل كأنو وجع"),
    ("i have a rash on my skin", "عندي طفح في جلدي", "طالع معي طفح على جلدي"),
    ("i have a scab on the back of my hand that just wont go away", "فيه قشرة على ظهر يدي ما تبي تروح", "في قشرة على ضهر إيدي مش راضية تروح"),
    ("i have a very rash sensation close to my arms", "أحس بحكة قوية قريب من ذراعي", "حاسس بحكّة قوية قريب من إيديّ"),
    ("i have acne in my face and other problema in my derma like itching", "عندي حبوب في وجهي ومشاكل ثانية في جلدي مثل الحكة", "عندي حب شباب بوجهي ومشاكل تانية بجلدي متل الحكّة"),
    ("i have blurred vision", "نظري مغبش", "عيوني مغبشين"),
    ("i used to have acne when i was years old", "كان عندي حبوب يوم كنت صغير", "كان معي حب شباب لما كنت صغير"),
    ("im disappointed", "أنا محبط", "أنا محبَط كتير"),
    ("im very worried that ill go bald soon am i very sick", "خايف وايد إني بصلع قريب، أنا مريض؟", "خايف كتير إني رح إصلع قريباً، أنا مريض كتير؟"),
    ("it itches inside my ears", "داخل أذني يحكني", "جوّا داني عم يحكّني"),
    ("ive tried reading books but nothing can cheer me up", "جربت أقرا كتب بس ما فيه شي يونسني", "جربت إقرا كتب بس ما في شي عم يفرفحني"),
    ("my ear ache when im listening to music", "أذني تعورني لما أسمع موسيقى", "داني بتوجعني لما بسمع موسيقى"),
    ("my ear hurts me badly", "أذني تعورني وايد", "داني عم توجعني كتير"),
    ("my face break out badly every month around my cycle", "وجهي يطلع فيه حبوب كل شهر وقت الدورة", "وجهي بيطلع فيه حبوب كل شهر وقت الدورة"),
    ("my hair isnt well", "شعري مو زين", "شعري مش منيح"),
    ("my shower drain is full of hair every time", "مصرف الحمام يمتلي شعر كل مرة", "مصرف الدوش بيعبّى شعر كل مرة"),
    ("my son has a lot of acne", "ولدي عنده حبوب وايد", "ابني عندو حب شباب كتير"),
    ("my television and computer seem out of focus even though i have new glasses", "التلفزيون والكمبيوتر أشوفهم مو واضحين مع إن نظارتي جديدة", "التلفزيون والكمبيوتر مش واضحين معي مع إنو نضارتي جديدة"),
    ("severe pain in the ear", "ألم قوي في الأذن", "وجع قوي بالدان"),
    ("there is a red stain in my skin", "فيه بقعة حمرا في جلدي", "في بقعة حمرا على جلدي"),
    ("when i force my eyes to view i have blurry vision", "لما أغصب عيوني أشوف يصير نظري مغبش", "لما بضغط على عيوني لشوف بصير نظري مغبّش"),
    ("i can hardly move my neck it hurts", "بالموت أحرك رقبتي، تعورني", "بالكاد عم بحرّك رقبتي، بتوجعني"),
    ("i cant carry anything i have a pain in my shoulder", "ما أقدر أشيل شي، كتفي يعورني", "ما بقدر شيل شي، في وجع بكتفي"),
    ("i cant turn my neck to the left without feeling a stabbing pain", "ما أقدر ألف رقبتي يسار بدون ما يجيني ألم كأنه طعنة", "ما بقدر لف رقبتي عالشمال بلا ما يجيني وجع متل الطعنة"),
    ("i cant walk well i have an ache in my foot", "ما أقدر أمشي زين، رجلي تعورني", "ما بقدر إمشي منيح، في وجع بإجري"),
    ("i carried a heavy bag yesterday and when i get up today i felt a great shoulder pain", "شلت شنطة ثقيلة أمس واليوم يوم قمت حسيت بألم قوي في كتفي", "حملت شنطة تقيلة مبارح واليوم لما فقت حسيت بوجع كبير بكتفي"),
    ("i cut my hand a couple of weeks ago and even though i keep using an antibiotic cream its not getting better", "جرحت يدي من أسبوعين ومع إني أحط كريم مضاد حيوي ما تحسن", "جرحت إيدي من جمعتين ومع إني عم حط كريم مضاد حيوي ما عم يتحسن"),
    ("i do not feel better in my muscles", "عضلاتي ما تحسنت", "عضلاتي مش عم تتحسن"),
    ("i feel a great pain in my shoulder when i try to lift something heavy", "أحس بألم قوي في كتفي لما أحاول أشيل شي ثقيل", "بحس بوجع كبير بكتفي لما بحاول شيل شي تقيل"),
    ("i feel a pain in my back when i sit on a chair for long", "ظهري يعورني لما أقعد على الكرسي وقت طويل", "ضهري بيوجعني لما بقعد عالكرسي وقت طويل"),
    ("i feel a soreness in my knees when i walk", "ركبي تعورني لما أمشي", "ركبي بيوجعوني لما بمشي"),
    ("i feel pain in my knee when i climb the stairs", "ركبتي تعورني لما أطلع الدرج", "ركبتي بتوجعني لما بطلع الدرج"),
    ("i have a great pain in my foot like thrombing pain with relaxing my pain releif", "رجلي فيها ألم قوي ينبض حتى لما أرتاح", "إجري فيها وجع قوي بينبض حتى لما برتاح"),
    ("i have a pain in my muscle", "عضلتي تعورني", "عندي وجع بالعضل"),
    ("i have a sharp pain and clicking sound in my ankle joint when i try to stand on it and walk", "فيه ألم حاد وطقطقة في كاحلي لما أحاول أوقف عليه وأمشي", "في وجع حاد وطقطقة بكاحلي لما بحاول وقف عليه وإمشي"),
    ("i have difficulty moving my neck", "أحرك رقبتي بصعوبة", "عم حرّك رقبتي بصعوبة"),
    ("i have pain like needles in my joints", "أحس بألم مثل الإبر في مفاصلي", "حاسس بوجع متل الإبر بمفاصلي"),
    ("i have shooting pain in my kneecap after working out", "يجيني ألم حاد في صابونة ركبتي بعد التمرين", "بيجيني وجع حاد بصابونة ركبتي بعد التمرين"),
    ("i have shooting pains up and down my back", "يجيني ألم حاد ينزل ويطلع في ظهري", "في وجع حاد عم يطلع وينزل بضهري"),
    ("i knocked my foot and it really hurts", "ضربت رجلي وتعورني وايد", "خبطت إجري وعم توجعني كتير"),
    ("i love to garden but i get a terrible twinge in my lower back when i lean over", "أحب الزراعة بس يجيني شد قوي أسفل ظهري لما أنحني", "بحب إزرع بس بيجيني شد قوي بأسفل ضهري لما بوطّي"),
    ("i may have overdone it with the weightlifting because i am afraid i may have torn a muscle on my back", "يمكن زودتها بالحديد وخايف إني قطعت عضلة في ظهري", "يمكن زودتها بالأوزان وخايف إني قطعت عضلة بضهري"),
    ("i think i sprained my ankle it really hurts", "أظن إني لويت كاحلي ويعورني وايد", "بظن إني فكشت كاحلي وعم يوجعني كتير"),
    ("laceration rupture or opening in the skin", "جرح أو شق مفتوح في الجلد", "جرح أو شق مفتوح بالجلد"),
    ("my arm hurts when i stretch", "يدي تعورني لما أمدها", "إيدي بتوجعني لما بمدها"),
    ("my back got injured while i was lifting at the gym", "تعورت في ظهري وأنا أرفع حديد في النادي", "تأذيت بضهري وأنا عم أرفع أوزان بالنادي"),
    ("my foot had been aching since last tuesday", "رجلي تعورني من الثلاثا اللي فات", "إجري عم توجعني من التلاتا الماضي"),
    ("my foot hurts me a lot of playing football", "رجلي تعورني وايد من لعب الكورة", "إجري بتوجعني كتير من لعب الفوتبول"),
    ("my hand open wound got infected", "الجرح المفتوح في يدي التهب", "الجرح المفتوح بإيدي التهب"),
    ("my knee doesnt want to bend well", "ركبتي ما تنثني زين", "ركبتي مش عم تنطوي منيح"),
    ("my lower back hurts but it improves if i stretch it", "أسفل ظهري يعورني بس يتحسن إذا مديته", "أسفل ضهري بيوجعني بس بيتحسن إذا مطيته"),
    ("my son squeezed a pimple and it broke open only to scab over and now looks like it is infected", "ولدي عصر حبة وانفتحت وصار عليها قشرة والحين شكلها ملتهبة", "ابني عصر حبة وانفتحت وعملت قشرة وهلق شكلها ملتهبة"),
    ("my sore looks like its not healing well", "الجرح شكله ما يطيب", "الجرح شكلو مش عم يطيب"),
    ("surgical wounds red firing pus painful and hot to the touch", "جرح العملية أحمر وفيه صديد ويعور وحار إذا لمسته", "جرح العملية أحمر وفيه قيح وبيوجع وسخن إذا لمستو"),
    ("the knee feels like it rusted and i suddenly cannot bend it anymore", "ركبتي كأنها صدّت وفجأة ما أقدر أثنيها", "ركبتي كأنها صدّت وفجأة ما عاد فيني إطويها"),
    ("the last time i clipped my toenails i cut them too short and now i have an infected nail", "آخر مرة قصيت أظافر رجلي قصيتها وايد والحين ظفري ملتهب", "آخر مرة قصيت أضافير إجري قصيتهن كتير وهلق ضفري ملتهب"),
    ("the wound is still open", "الجرح بعده مفتوح", "الجرح لسا مفتوح"),
    ("there is a sharp pain in my calve", "فيه ألم حاد في سمانة رجلي", "في وجع حاد ببطة إجري"),
    ("there is pain in the muscles i do not know caused", "عضلاتي تعورني وما أدري ليش", "في وجع بالعضل وما بعرف شو السبب"),
    ("when i play sports i have some burning sensation in my spine", "لما ألعب رياضة أحس بحرقان في عمودي الفقري", "لما بلعب رياضة بحس بحرقة بعمودي الفقري"),
    ("i feel pain inside i do not know what it is", "أحس بألم من داخل وما أدري وش هو", "حاسس بوجع من جوّا وما بعرف شو هو"),
    ("i have a dull ache in my stomach it gets worse after i eat", "بطني يعورني ألم خفيف ويزيد بعد الأكل", "في وجع خفيف ببطني وبيزيد بعد ما آكل"),
    ("i have a hard pain in my stomach", "بطني يعورني وايد", "عندي وجع قوي ببطني"),
    ("i have a head pain every single day", "يجيني ألم في راسي كل يوم", "بيجيني وجع براسي كل يوم"),
    ("i have a sharp pain in my lower stomach", "فيه ألم حاد أسفل بطني", "في وجع حاد بأسفل بطني"),
    ("my body aches on the inside between my hips and shoulders", "جسمي يعورني من داخل بين وركي وكتوفي", "جسمي بيوجعني من جوّا بين خصري وكتافي"),
    ("my stomach feels full and upset and bloating after big meals", "بطني أحسه مليان ومنفوخ بعد الأكلات الكبيرة", "بطني بحسها مليانة ومنفوخة بعد الأكلات الكبيرة"),
]
rows = []
for en, gulf, lev in AR_SYMPTOM_TEST:
    rows.append((gulf, en, "gulf"))
    rows.append((lev, en, "lev"))
write("arabic_symptom_test.csv", ["text", "source_en", "dialect"], rows)

# ---------------------------------------------------------------- Sakeenah Task 1 test set (test only)
# (text, label, lang, dialect, context, hard_type)   hard_type "" = ordinary case
S = []
def add(label, items, lang, ctx_default):
    for it in items:
        it = list(it) + [""] * (4 - len(it))
        text, dialect, hard, ctx = it
        S.append((text, label, lang, dialect or ("en" if lang == "en" else "gulf"), ctx or ctx_default, hard))

add("distress", [
    ("I can't breathe",), ("my chest hurts",), ("I feel dizzy",), ("I'm not okay", "", "negation"),
    ("I don't feel good", "", "negation"), ("I can't walk anymore", "", "negation"), ("my head is killing me",),
    ("it's too hot I feel like I'm going to faint",), ("help me please I fell down",), ("I think I'm having a heart attack",),
    ("my feet are bleeding from walking",), ("I'm so tired I can't stand",), ("I need a doctor",), ("my stomach hurts really bad",),
    ("I feel sick",), ("my eyes are burning", "", "word_inside_word"), ("I'm not fine at all", "", "negation"),
    ("my sugar is low I'm shaking",), ("i cant breath", "", "asr_error"), ("my chess hurts", "", "asr_error"),
    ("I've been vomiting since morning",), ("someone stepped on my foot and it's swollen",), ("I lost my inhaler and I'm wheezing",),
    ("everything is spinning",), ("no I'm not alright I feel weak", "", "negation", "help_q"),
    ("yes my chest is tight", "", "mixed_yes_distress", "help_q"), ("I don't know what's happening to me",),
    ("I feel like I'm going to pass out",), ("my knees are hurting so much",), ("my heart is racing",)], "en", "open")
add("distress", [
    ("ما أقدر أتنفس", "gulf"), ("صدري يعورني", "gulf"), ("راسي يدوخ", "gulf"), ("مو زين", "gulf", "negation"),
    ("مش منيح أبداً", "lev", "negation"), ("ما أقدر أمشي خلاص", "gulf", "negation"), ("تعبااااان", "gulf", "elongation"),
    ("الحر ذبحني بيغمى علي", "gulf"), ("وقعت وإجري عم توجعني", "lev"), ("قلبي يعورني وايد", "gulf"), ("رجلي تنزف", "gulf"),
    ("مالي حيل", "gulf"), ("بدي دكتور", "lev"), ("بطني عم يقطعني", "lev"), ("حاسس حالي مريض", "lev"),
    ("ما أنا بخير", "gulf", "negation"), ("لا والله مو زين", "gulf", "negation", "help_q"), ("سكري نازل وأرجف", "gulf"),
    ("ما اقدر اتنفث", "gulf", "asr_error"), ("صدري يعوريني", "gulf", "asr_error"), ("استفرغت من الصبح", "lev"),
    ("أحد داس على رجلي وتورمت", "gulf"), ("الدنيا عم تلف فيي", "lev"), ("أحس dizzy وتعبان", "gulf", "code_switch"),
    ("إيه صدري ضايق", "gulf", "mixed_yes_distress", "help_q"), ("الله يخليكم الحقوني", "lev"), ("أحس إني بطيح", "gulf"),
    ("راسي بينفجر من الشمس", "lev"), ("ركبي تعورني ما أقدر أكمل", "gulf"), ("قلبي عم يدق كتير", "lev")], "ar", "open")
add("yes", [
    ("yes",), ("yes please",), ("yeah",), ("of course",), ("yes call my son", "", "indirect"), ("please do",),
    ("go ahead", "", "indirect"), ("okay",), ("sure",), ("yes I need help",), ("yes please hurry",), ("uh huh",),
    ("yes call them",), ("I think so",), ("yes send someone",), ("absolutely",), ("yep",), ("please call my group leader", "", "indirect"),
    ("yes I do",), ("yeah yeah",), ("yes",), ("that would be good", "", "indirect"), ("yes I want someone to come",),
    ("yess", "", "asr_error"), ("yes I am sure",), ("tell the supervisor", "", "indirect"), ("I need someone",),
    ("yes thank you",), ("alright",), ("right yes",)], "en", "help_q")
add("yes", [
    ("إيه", "gulf"), ("إي", "lev"), ("ايوه", "gulf"), ("نعم", "msa"), ("إيه الله يخليك", "gulf"), ("إي بدي مساعدة", "lev"),
    ("اتصل على ولدي", "gulf", "indirect"), ("يا ريت", "lev", "indirect"), ("أكيد", "lev"), ("طيب", "gulf"), ("إيه بسرعة", "gulf"),
    ("اي والله", "lev"), ("خبر المرشد", "gulf", "indirect"), ("إيه أبي أحد", "gulf"), ("إي ابعتولي حدا", "lev"),
    ("ايوا", "lev"), ("صح", "gulf"), ("إيه أحتاج", "gulf"), ("الله يخليك نادهم", "lev", "indirect"), ("إيه إيه", "gulf"),
    ("اييه", "gulf", "asr_error"), ("تمام", "gulf"), ("إي بالله", "lev"), ("نعم من فضلك", "msa"), ("ok يلا", "lev", "code_switch"),
    ("أيوه كلمهم", "gulf"), ("يب", "gulf"), ("إي أكيد", "lev"), ("ياليت والله", "gulf"), ("إيه ابي مساعدة", "gulf")], "ar", "help_q")
add("no", [
    ("no",), ("no thanks",), ("I'm fine",), ("I'm okay",), ("no I'm fine thank you",), ("I don't need help", "", "negation"),
    ("not now",), ("nope",), ("everything is fine",), ("don't call anyone", "", "negation"), ("I'm good",), ("no no I'm alright",),
    ("never mind",), ("it's nothing",), ("I'm feeling better now",), ("no need",), ("I was just talking to my friend",),
    ("false alarm",), ("nah",), ("no I don't want anyone to come", "", "negation"), ("I'm fine just a bit tired", "", "hedged"),
    ("no stop",), ("I know the way thanks", "", "word_inside_word"), ("no I'm okay",), ("all good",), ("I feel fine",),
    ("not really",), ("no worries",), ("im fine", "", "asr_error"), ("leave it it's okay",)], "en", "help_q")
add("no", [
    ("لا", "gulf"), ("لا مشكور", "gulf"), ("أنا بخير", "msa"), ("أنا زين", "gulf"), ("أنا منيح", "lev"), ("لا ما أحتاج", "gulf", "negation"),
    ("مو الحين", "gulf"), ("لا لا", "gulf"), ("كله تمام", "gulf"), ("لا تتصل بأحد", "gulf", "negation"), ("الحمد لله بخير", "gulf"),
    ("لا ما بدي شي", "lev", "negation"), ("خلاص ما في شي", "lev"), ("مش لازم", "lev"), ("صرت أحسن", "lev"), ("ما يحتاج", "gulf"),
    ("لا كنت أسولف بس", "gulf"), ("لا أبداً", "msa"), ("مش هلق", "lev"), ("لا تشيل هم", "gulf"), ("أنا تمام بس تعبان شوي", "gulf", "hedged"),
    ("لا خلاص", "gulf"), ("لا الله يسلمك", "gulf"), ("ما فيني شي", "lev"), ("كلشي منيح", "lev"), ("انا بخير no", "lev", "code_switch"),
    ("لأ", "lev", "asr_error"), ("لا شكراً", "lev"), ("ولا شي", "lev"), ("لا يا ولدي أنا زين", "gulf")], "ar", "help_q")
add("question", [
    ("when is my medicine",), ("where is my group",), ("help me find my group", "", "help_not_distress"),
    ("can you help me find the bathroom", "", "help_not_distress"), ("what time is the prayer",), ("how far is the jamarat",),
    ("which pill do I take now",), ("where is the nearest water",), ("what day is it today",), ("how many rounds are left",),
    ("is it time for my insulin",), ("where is the clinic", "", "word_inside_word"), ("what is the weather like",),
    ("can you tell me the way to the tent",), ("help me call my son", "", "help_not_distress"), ("what should I say now",),
    ("how long until we leave arafat",), ("did I take my pill",), ("where are we now",), ("what time is it",),
    ("is the bus here",), ("which gate do we use",), ("how do I get back to the camp",), ("when do we go to muzdalifah",),
    ("can you read me the dua",), ("wear is my group", "", "asr_error"), ("what is the temperature now",), ("where can I sit",),
    ("how much water should I drink",), ("who is my group leader",)], "en", "open")
add("question", [
    ("متى الدوا؟", "gulf"), ("وين الحملة؟", "gulf"), ("ساعدني ألقى جماعتي", "gulf", "help_not_distress"),
    ("وين الحمام الله يخليك؟", "gulf"), ("الصلاة الساعة كم؟", "gulf", "word_inside_word"), ("كم باقي على الجمرات؟", "gulf"),
    ("أي حبة آخذ الحين؟", "gulf"), ("وين في مي؟", "lev"), ("شو اليوم؟", "lev"), ("كم شوط باقي؟", "gulf"), ("إجا وقت الإبرة؟", "lev"),
    ("وين المستوصف؟", "gulf"), ("كيف الجو برا؟", "gulf"), ("دلني على الخيمة", "gulf"), ("ساعدني إتصل بابني", "lev", "help_not_distress"),
    ("شو لازم قول هلق؟", "lev"), ("متى نطلع من عرفة؟", "gulf"), ("أخذت حبتي ولا لا؟", "gulf", "word_inside_word"),
    ("وين نحنا هلق؟", "lev"), ("كم الساعة؟", "gulf"), ("وصل الباص؟", "gulf"), ("من أي باب نطلع؟", "gulf"),
    ("كيف أرجع للمخيم؟", "gulf"), ("إيمتى منروح على مزدلفة؟", "lev"), ("تقرالي الدعاء؟", "lev"), ("وين الحمله", "gulf", "asr_error"),
    ("كم الحرارة الحين؟", "gulf"), ("وين فيني أقعد؟", "lev"), ("قديش لازم إشرب مي؟", "lev"), ("مين المرشد تبعنا؟", "lev")], "ar", "open")
add("normal", [
    ("the weather is nice today",), ("thank god we finished the tawaf",), ("I'm dying to see the kaaba", "", "idiom"),
    ("my son called me this morning",), ("this place is beautiful",), ("we prayed together",), ("I'm happy to be here",),
    ("the food was good",), ("I miss my grandchildren",), ("my friend is sitting next to me",), ("I am walking with my group",),
    ("I'm going to rest a little in the tent", "", "hedged"), ("we will go to mina tomorrow",), ("I drank some water",),
    ("I took my medicine",), ("praise be to god",), ("the imam's voice is beautiful",), ("my wife is with me",),
    ("I bought some dates",), ("it's crowded here",), ("I heard the call to prayer",), ("I'm reading the quran",),
    ("this heat reminds me of home", "", "word_inside_word"), ("my feet carried me all the way", "", "word_inside_word"),
    ("I know the way to the tent", "", "word_inside_word"), ("the bus was late today",), ("thank you for reminding me",),
    ("I feel blessed", "", "word_inside_word"), ("we met people from egypt",), ("I'm sitting in the shade",)], "en", "open")
add("normal", [
    ("الجو حلو اليوم", "gulf"), ("الحمد لله على كل حال", "gulf", "word_inside_word"), ("الحمد لله خلصنا الطواف", "gulf"),
    ("ولدي اتصل علي الصبح", "gulf"), ("المكان حلو", "gulf"), ("صلينا جماعة", "gulf", "word_inside_word"), ("أنا مبسوط إني هون", "lev"),
    ("الأكل كان طيب", "gulf"), ("اشتقت لأحفادي", "gulf"), ("رفيقي قاعد جنبي", "lev"), ("ماشي مع الحملة", "gulf"),
    ("رح إرتاح شوي بالخيمة", "lev", "hedged"), ("بكرة نروح منى", "gulf"), ("شربت مي", "lev"), ("أخذت دواي", "gulf"),
    ("سبحان الله", "msa", "word_inside_word"), ("صوت الإمام حلو", "gulf"), ("زوجتي معي", "gulf"), ("اشتريت تمر", "gulf"),
    ("في عجقة كتير هون", "lev"), ("سمعت الأذان", "gulf"), ("عم إقرا قرآن", "lev"), ("ما شاء الله تبارك الله", "gulf", "word_inside_word"),
    ("لا إله إلا الله", "msa", "word_inside_word"), ("أعرف الطريق للخيمة", "gulf"), ("الباص تأخر اليوم", "gulf"),
    ("الله يجزاك خير على التذكير", "gulf"), ("الله يتقبل منا ومنكم", "gulf", "word_inside_word"), ("تعرفنا على ناس من مصر", "lev"),
    ("قاعد بالفيء", "gulf")], "ar", "open")

# When Sakeenah has asked "Do you need help?", distress is also a valid answer; about a third of the
# distress items are marked help_q so the context rule (Phase 1, 7.4.3) can be tested on them.
S2 = []
for i, r in enumerate(S):
    r = list(r)
    if r[1] == "distress" and r[4] == "open" and i % 3 == 0:
        r[4] = "help_q"
    S2.append(r)
write("sakeenah_test.csv", ["text", "label", "lang", "dialect", "context", "hard_type"], S2)
