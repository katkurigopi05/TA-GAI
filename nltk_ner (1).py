### Named-entity categories

'''
ORGANIZATION - Georgia-Pacific Corp., WHO
PERSON - Eddy Bonte, President Obama
LOCATION - Murray River, Mount Everest
DATE - June, 2008-06-29
TIME - two fifty a m, 1:30 p.m.
MONEY - 175 million Canadian Dollars, GBP 10.40
PERCENT - twenty pct, 18.75 %
FACILITY - Washington Monument, Stonehenge
GPE - South East Asia, Midlothian 
'''

# ------------------------------------------------------------------------------------------------------------------------------------------ 
### An example

text = '''Bush was born on July 6, 1946, in New Haven,
Connecticut. After graduating from Yale University in 1968
and Harvard Business School in 1975, he worked in the oil industry.
Bush married Laura Welch in 1977 and unsuccessfully ran for the U.S.
House of Representatives shortly thereafter.
He later co-owned the Texas Rangers baseball team before defeating Ann
Richards in the 1994 Texas gubernatorial election.
Bush was elected President of the United States in 2000
when he defeated Democratic incumbent Vice President Al Gore
after a close and controversial win that involved a stopped recount
in Florida. He became the fourth person to be elected president
while receiving fewer popular votes than his opponent.[3]
Bush is a member of a prominent political family and is the
eldest son of Barbara and George H. W. Bush, the 41st President
of the United States. He is only the second president to assume
the nation's highest office after his father, following the
footsteps of John Adams and his son, John Quincy Adams.[4]
His brother, Jeb Bush, a former Governor of Florida, was a
candidate for the Republican presidential nomination in the
2016 presidential election. His paternal grandfather,
Prescott Bush, was a United States Senator from Connecticut.'''
import nltk
for i in nltk.sent_tokenize(text):
    words = nltk.word_tokenize(i)
    tagged = nltk.pos_tag(words)
    named_entity = nltk.ne_chunk(tagged)
    named_entity.draw()
	
# get a list of named entities

org = []
person = []
GPE = []

for i in nltk.sent_tokenize(text):
    words = nltk.word_tokenize(i)
    tagged = nltk.pos_tag(words)
    named_entity = nltk.ne_chunk(tagged)
   
    for i in named_entity.subtrees():
        if i.label() == 'ORGANIZATION': 
            org.append(' '.join([w[0] for w in i.leaves()])) 
        elif i.label() == 'PERSON':
            person.append(' '.join([w[0] for w in i.leaves()]))
        elif i.label() == 'GPE':
            GPE.append(' '.join([w[0] for w in i.leaves()]))

print(org)
print()
print(person)
print()
print(GPE)
