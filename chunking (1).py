### 1. Chunking

# A(Noun phrase) Verb B(Noun phrase)
import nltk
text = '''
Joseph Robinette Biden Jr. is an American politician serving as the 46th and current president of the United States. A member of the Democratic Party, 
he is elected the 47th vice president from 2009 to 2017 under Barack Obama and represented Delaware in the United States Senate from 1973 to 2009.
Raised in Scranton, Pennsylvania, and New Castle County, Delaware, Biden studied at the University of Delaware before earning his law degree from Syracuse University in 1968. 
He was elected the Castle County Council in 1970 and became the sixth-youngest senator in American history when he was elected the U.S. Senate from Delaware in 1972, 
at the age of 29. Biden was a longtime Senate Foreign Relations Committee member and eventually became its chairman. He chaired the Senate Judiciary Committee from 1987 to 1995, 
dealing with drug policy, crime prevention, and civil liberties issues; led the effort to pass the Violent Crime Control and Law Enforcement Act and the Violence Against Women Act; 
and oversaw six U.S. Supreme Court confirmation hearings, including the contentious hearings for Robert Bork and Clarence Thomas. 
He ran for the Democratic presidential nomination in 1988 and again in 2008.
'''

sent = nltk.sent_tokenize(text)
for i in sent:
    words = nltk.word_tokenize(i)
    tagged = nltk.pos_tag(words)
    chunkstyle = "A_Verb_B:{<PRP|NN.*>+<VB.?>+<DT|IN|JJ.?>*<NN.?>+}" # <NN.?> include NN, but <NN.+> doesn't include NN, beware
    chunkparser = nltk.RegexpParser(chunkstyle) 
    chunked = chunkparser.parse(tagged)
    chunked.draw()    
    
# adjective + noun 
import nltk
text = '''By design, a blockchain is resistant to modification of the data.
It is "an open, distributed ledger that can record transactions
between two parties efficiently".[7]
For use as a distributed ledger, a blockchain is typically managed by a
peer-to-peer network collectively adhering to a protocol for inter-node
communication and validating new blocks. Once recorded, the data in any
given block cannot be altered retroactively without alteration of all
blocks, which requires consensus of the network majority.
Although blockchain records are not unalterable, blockchains is the key for 
secured transactions, and expedited varifications. However,
the Bitcoin payment network is
an unregulated network, which is always criticized for illegal transactions
'''
sent = nltk.sent_tokenize(text)
chunkstyle = 'Chunk:{<JJ.?>+<NN.*>+}'
parser = nltk.RegexpParser(chunkstyle)
for i in sent:
    words = nltk.word_tokenize(i)
    tagged = nltk.pos_tag(words)
    chunked = parser.parse(tagged)
    chunked.draw()
# ------------------------------------------------------------------------------------------------------------------------------------------ 
### 2. Extracting Chunking Phases

import nltk
brown = nltk.corpus.brown
print(brown.tagged_sents()) # TL suffix means title

import nltk
cp = nltk.RegexpParser("Chunk:{<VB.?><NN.?>}")
brown = nltk.corpus.brown
for sent in brown.tagged_sents()[:10]:
    tree = cp.parse(sent)
    for subtree in tree.subtrees():
        if subtree.label() == 'Chunk': # only show the extracted chunks
            print(subtree)
            print(subtree.leaves())

# ------------------------------------------------------------------------------------------------------------------------------------------ 
### 3. another example, extract all adjectives near the word "service" and all adjectives in the VP that contain the word "service"
jjlist = []
text = "I bought a laptop in September 2019. Something went wrong with the laptop and it was not starting at all. So i have to send it to Dell warehouse as they don't have any local representatives anywhere who will provide technical support. So i send the system back to the company. After checking they told me that few of the parts were damaged due to some liquid in it. Now. i remember that there was no incident happened with the system that the liquid have gone inside. Still when they told me that i have to pay for the parts i paid it. After taking the payment i got an email from the company after a week saying that they don't have parts in stock and it will take some time for them to receive it. So me left with no option have to wait for the parts to come in and the system getting repaired. The service was very disappointing. I requested them for a loaner system as it was because of them that the repair was getting delayed. But they clearly denied to provide me any kind of courtesy help. I received the system after 2 months. When i received the system it was giving me some error immediately after starting. So I called up the Dell technical team. I was on call with them for almost 2 hours 15 mins and I did everything they told me to do. Even we tried to format the system but due to problem the system was not getting formatted. So the technician again gave me one and only option that send us the system and we will repair it and give it back to you. No even after payment almost $1,200 i am unable to use the system since last more than 3 months and I don't know still how much longer. They have the worst service. This time also they gave me one and only option to send them the system. They didn't even had courtesy of saying that as this was our fault we will send someone on site inspite the guy was telling me to pay money and buy higher level warranty then only someone will come to my office to repair it."
chunk = '''
NP: {<JJ.?><NN.*>} # the first phrase get priority to be recognized
VP: {<NN.*><VB.?><RB>?<JJ.?>}
'''
parser = nltk.RegexpParser(chunk)
pos = nltk.pos_tag(nltk.word_tokenize(text))
tree = parser.parse(pos)
for subtree in tree.subtrees():
     if subtree.label() == "NP" and "service" in [i[0] for i in subtree.leaves()]:
          jjlist.append(subtree.leaves()[0][0])
     if subtree.label() == "VP" and "service" in [i[0] for i in subtree.leaves()]:
          jjlist.append(subtree.leaves()[-1][0])
print(jjlist)
