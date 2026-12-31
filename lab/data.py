"""Controlled multilingual inventory task. No CLaS test questions or labels."""
# Each question consists of a prefix, a bin ID and a suffix. Each answer
# consists of an opening, a decimal count and a closing. Token IDs represent
# entire phrases, not subwords. The network never receives a language code.
LANG = {
'zh':['中文','货箱 ',' 里有多少件物品？','共有 ',' 件。'],
'en':['英语','How many items are in bin ','?','There are ',' items.'],
'de':['德语','Wie viele Teile sind im Behälter ','?','Es sind ',' Teile.'],
'fr':['法语','Combien de pièces y a-t-il dans le bac ',' ?','Il y a ',' pièces.'],
'es':['西班牙语','¿Cuántas piezas hay en la caja ','?','Hay ',' piezas.'],
'ko':['韩语','상자 ',' 안에 물건이 몇 개 있나요?','총 ','개입니다.'],
'ru':['俄语','Сколько предметов в ящике ','?','Количество предметов — ','.'],
'hi':['印地语','डिब्बे ',' में कितनी वस्तुएँ हैं?','कुल ',' वस्तुएँ हैं।'],
'ar':['阿拉伯语','كم عدد القطع في الصندوق ','؟','عدد القطع هو ','.'],
'cs':['捷克语','Kolik kusů je v boxu ','?','Počet kusů je ','.'],
'el':['希腊语','Πόσα τεμάχια έχει το κιβώτιο ',';','Υπάρχουν ',' τεμάχια.'],
'fa':['波斯语','در جعبهٔ ',' چند قطعه وجود دارد؟','تعداد قطعات ',' است.'],
'vi':['越南语','Trong hộp ',' có bao nhiêu món đồ?','Có ',' món đồ.'],
'uk':['乌克兰语','Скільки предметів у ящику ','?','Кількість предметів — ','.'],
'mt':['马耳他语','Kemm hemm oġġetti fil-kaxxa ','?','Hemm ',' oġġett.'],
'no':['挪威语','Hvor mange deler er det i kasse ','?','Det er ',' deler.'],
'sw':['斯瓦希里语','Kuna vitu vingapi kwenye sanduku ','?','Kuna vitu ','.'],
'th':['泰语','ในกล่อง ',' มีของกี่ชิ้น','มีของ ',' ชิ้น'],
'tr':['土耳其语','Kutu ',' içinde kaç parça var?','Toplam ',' parça var.'],
'ja':['日语','箱','には何個入っていますか？','全部で','個です。']}
SOURCES=list(LANG)[:-1]
# All counts are distinct. The arithmetic rule only creates labels offline.
COUNTS=[(i*17+11)%36+11 for i in range(36)]
BINS=[f'K{i+1:02}' for i in range(36)]
# Reuse equal phrases across languages, e.g. question marks.
VOCAB=['<pad>','<bos>','<assistant>','<eos>']+BINS+list(map(str,COUNTS))
for row in LANG.values():
    for p in row[1:]:
        if p not in VOCAB: VOCAB.append(p)
def question(l,i):
    r=LANG[l]
    return r[1]+BINS[i]+r[2]
def prompt(l,i):
    r=LANG[l]
    return [1,VOCAB.index(r[1]),4+i,VOCAB.index(r[2]),2]
def answer(l,i):
    r=LANG[l]
    return [VOCAB.index(r[3]),40+i,VOCAB.index(r[4]),3]
def split(l,i):
    if i<9:return 'calibration'
    if l=='ja':return 'train'
    if (i+SOURCES.index(l))%3==0:
        return 'dev' if i<18 else 'test'
    return 'train'
def pairs(fold):
    return [(l,i) for l in SOURCES for i in range(36) if split(l,i)==fold]
def decode(ids):
    a=list(ids)
    return ''.join(VOCAB[v] for v in a[:a.index(3) if 3 in a else len(a)])
