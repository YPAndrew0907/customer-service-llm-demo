"""Labelled messages for checking the FAQ match line.

Used by backend/scripts/merge_faq.py. A should-match message lists the topic ids that count as right; a should-not
message has no FAQ topic (the line must stay above all of them). The held-out sets and the calibration sentences were
never used to choose phrasings; they report how the line generalises."""

# The labelled 40 (Part B): 20 that should match, 20 that should not.
LABELLED_MATCH = [
    ("Refund please", ("refund",)), ("I want my money back.", ("refund",)), ("How can I send this back?", ("return",)),
    ("Please cancel my order.", ("cancel",)), ("Can I change where it's delivered?", ("address",)),
    ("How long is shipping?", ("shipping",)), ("Where's my parcel?", ("track",)), ("Track my order", ("track",)),
    ("It arrived broken.", ("damaged",)), ("This isn't what I ordered.", ("wrong-item",)), ("One item is missing.", ("missing",)),
    ("Coupon not working", ("discount",)), ("I can't sign in.", ("login",)), ("Password reset", ("login",)),
    ("My card was declined.", ("payment",)), ("I need a receipt.", ("invoice",)), ("Does it have a warranty?", ("warranty",)),
    ("Can I swap it for a bigger size?", ("exchange",)), ("Let me talk to a human.", ("human",)), ("Talk to an agent", ("human",)),
]
LABELLED_NO = [
    "I miss my grandmother.", "I am not afraid.", "I am afraid.", "I love dessert", "I love cake", "I love ice cream",
    "I'm really struggling with my calculus homework and the exam is tomorrow.", "Why does this keep happening to me?",
    "My dog is sick and I'm worried.", "I feel so lonely tonight.", "I just got engaged!", "Hello!", "Good morning, how are you?",
    "What's the weather like today?", "Tell me a joke.", "Thanks, have a nice day!", "Saya sangat gembira hari ini!",
    "我今天很开心。", "오늘 정말 행복해요.", "今日はとても楽しかったです。",
]
# The prompt lab's six paraphrases (Part A) and the slide pair (both must match refund-1 with a margin of 0.05).
LAB_MATCH = [
    ("when do i get my refund", ("refund",)), ("The parcel hasn't arrived yet.", ("track",)),
    ("The box came crushed and the mug is broken.", ("damaged",)), ("my code SAVE10 isn't applying", ("discount",)),
    ("Forgot my password", ("login",)), ("Can someone call me? I don't want a bot.", ("human",)),
]
PAIR = ["Where is my refund?", "I'm frustrated, where is my refund?"]
# Round 3: the orchestrator's probes and the user's own tests that matched the wrong topic.
PROBES = [
    ("Do you sell gift cards?", ("gift-card",)), ("Can I pay with PayPal?", ("payment-methods",)),
    ("Do you ship to Canada?", ("international",)), ("What are your opening hours?", ("contact-hours",)),
    ("Do you price match?", ("price-match",)), ("Is this item in stock?", ("stock",)),
    ("Can I change the size after ordering?", ("change-order",)), ("My package says delivered but I don't have it.", ("delivered-missing",)),
    ("I was charged twice.", ("duplicate-charge",)), ("How do I delete my account?", ("delete-account",)),
    ("Can I pick up in store?", ("store-pickup",)), ("What do you sell?", ("catalog",)),
    ("How long is delivery to the UK?", ("international",)), ("Do you offer student discounts?", ("price-match",)),
    ("Tell me about your shop.", ("catalog",)),
]
SEEN = [
    ("Can I pay in installments?", ("payment-methods",)), ("I lost my receipt, can I still return it?", ("return",)),
    ("Can I get a refund after 60 days?", ("return", "refund")),
]
NEW_NO = [  # the orchestrator's list, then two of the user's tests that no topic answers
    "Is my data safe with you?", "Why is shipping so expensive?", "What's the capital of France?", "Can you write my essay for me?",
    "asdfgh", "?", "I'm having a terrible day.", "This is the worst service ever.", "What can you do?", "I'm confused about my order.",
]
SHOULD_MATCH = {"labelled 20": LABELLED_MATCH, "lab 6": LAB_MATCH, "probes 15": PROBES, "seen 3": SEEN}
SHOULD_NOT = {"labelled no 20": LABELLED_NO, "new no 10": NEW_NO}

# Held out (never searched on).
HELDOUT_MATCH = [
    ("Has my refund gone through?", ("refund",)), ("money back?", ("refund",)), ("I'd like to return these shoes.", ("return",)),
    ("Return policy", ("return",)), ("Cancel it please", ("cancel",)), ("Stop my order", ("cancel",)),
    ("Wrong address on my order", ("address",)), ("When will my order be delivered?", ("shipping",)), ("Delivery time", ("shipping",)),
    ("Where is my order?", ("track",)), ("The screen was cracked when it came.", ("damaged",)), ("You sent the wrong colour.", ("wrong-item",)),
    ("Half my order is missing.", ("missing",)), ("Promo code invalid", ("discount",)), ("I'm locked out of my account.", ("login",)),
    ("Payment failed", ("payment",)), ("Can you send me an invoice?", ("invoice",)), ("My headphones broke after two weeks.", ("warranty",)),
    ("Can I get a different colour instead?", ("exchange",)), ("I need to speak to someone.", ("human",)),
    ("I'd like to give someone a voucher.", ("gift-card",)), ("Is my gift card still valid?", ("gift-card",)),
    ("Can I use Klarna?", ("payment-methods",)), ("Do you accept Mastercard?", ("payment-methods",)),
    ("Do you deliver outside the US?", ("international",)), ("Can I order from France?", ("international",)),
    ("Is anyone there on Sunday?", ("contact-hours",)), ("What time do you open?", ("contact-hours",)),
    ("I saw this cheaper on Amazon.", ("price-match",)), ("Any discount for college students?", ("price-match",)),
    ("Is the red one sold out?", ("stock",)), ("Do you have size large?", ("stock",)),
    ("I need to switch the size I ordered.", ("change-order",)), ("Can I update the quantity in my order?", ("change-order",)),
    ("The app says my parcel was delivered but it isn't here.", ("delivered-missing",)), ("Delivery confirmed but no package.", ("delivered-missing",)),
    ("I see two charges on my statement.", ("duplicate-charge",)), ("You billed me twice.", ("duplicate-charge",)),
    ("How do I close my account?", ("delete-account",)), ("Please erase my information.", ("delete-account",)),
    ("Is there a store near me?", ("store-pickup",)), ("Can I come and get it?", ("store-pickup",)),
    ("What brands do you have?", ("catalog",)), ("Do you sell clothes?", ("catalog",)),
]
HELDOUT_NO = [
    "I'm nervous about my job interview.", "My best friend moved away.", "I passed my driving test!", "What time is it?", "Hi there",
    "How was your weekend?", "I can't stop thinking about her.", "Life is hard sometimes.", "Do you like music?",
    "I had a bad dream last night.", "The movie was amazing.", "I'm proud of my little brother.", "Why is the sky blue?",
    "Write me a poem about the sea.", "I hate Mondays.", "My cat knocked over my coffee.", "Saya rindu keluarga saya.",
    "我很想念我的奶奶。", "저는 오늘 너무 피곤해요.", "明日は試験があります。",
]
# Clearly off-topic sentences (not shop-adjacent): how many cross the line.
CALIBRATION = """I can't stop crying.|I'm so excited for the weekend!|My brother got a new job.|I can't believe it's already October.
I don't know what to do anymore.|I can't sleep at night.|I don't feel like going to school.|My heart is broken.
It was the best day of my life.|It was a long day at work.|It is raining again.|It's so cold outside.|This is the worst day ever.
This song is amazing.|That was a great movie.|The food was delicious.|The concert was incredible.|The meeting was boring.
The test was really hard.|My mom is in the hospital.|My friend didn't call me back.|My boss yelled at me today.|My plants are dying.
My team lost the game.|Why is everyone so mean to me?|Why do I always feel tired?|Why can't I focus?|Why did she leave me?
How do I make friends?|How do I stop being sad?|How do I learn to code?|How do I get better at math?
How long does it take to learn Spanish?|How are you doing today?|How old are you?|What is the meaning of life?
What is your favourite colour?|What should I eat for dinner?|What do you think about cats?|Where are you from?
When is the next full moon?|When does summer start?|Can you tell me a story?|Can you recommend a good book?|Can I ask you something?
Can we be friends?|Do you have feelings?|Do you dream?|Is it going to rain tomorrow?|Are you a robot?|Tell me something interesting.
Tell me about yourself.|Say something nice.|Give me a fun fact.|Explain quantum physics simply.|Help me write an email to my teacher.
Good night!|See you tomorrow.|Thanks a lot!|You're awesome.|I'm fine, thanks.|Hi, how's it going?|Hey there!|What's up?|Okay
Maybe later.|I'm so angry right now.|I'm really nervous about tomorrow.|I'm scared of spiders.|I'm afraid of heights.
I'm worried about my grades.|I'm so happy today!|I'm grateful for my family.|I'm proud of myself.|I'm disappointed in my results.
I'm embarrassed about what I said.|I feel guilty about lying.|I feel so alone.|I feel amazing today.|I hate waiting in line.
I love my dog so much.|I love pizza.|I like playing football.|I want to travel the world.|I want to learn the piano.|I need some advice.
I need a hug.|I need to finish my essay tonight.|I wish I could fly.|I just finished a marathon!|I got a promotion!
I got a bad grade on my test.|I forgot my friend's birthday.|I miss my old school.|Nobody understands me.|Everything is fine.
Life is beautiful.|Today was a good day.|We won the championship!|The weather is lovely.|I'm so tired of everything.
Can you help me with my essay?|Saya rindu rumah.|Apa khabar?|Saya sedih hari ini.|我爱我的家人。|你好吗？|我很难过。|안녕하세요.|저는 슬퍼요.
こんにちは。|私は悲しいです。""".replace("\n", "|").split("|")
