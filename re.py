### basic usages
import re
text = "101 COM    Computers 205 MAT   Mathematics 89 ENG   English"

# spliting
re.split(r'\s',text) # split the text with a single space
re.split(r'\s+',text) # split the text with one or more space

# find out all the numbers
re.findall(r'\d',text)

# find out all consecutive numbers
re.findall(r'\d{1,3}',text) # upper bound is inclusive
re.findall(r'\d+',text) # this is the same

# does not work
re.findall(r'\d?',text) # not work
re.findall(r'\d*',text) # not work, need to pay attention to the modifier

# all single letter and number
re.findall(r'\w',text) # any letter include numbers check the results, not including punctuations

# only chunks of letter and number
re.findall(r'\w+',text) # this will get rid of all empty spaces= re.findall('[A-Za-z0-9]+',text) # obtain any chunk of texts, no matter it is a word or a number, or anything

# obtain course name
re.findall(r'[a-z]+',text) # + means 1 or more, and [a-z] specifies that what we need is lower case characters
re.findall(r'[A-Z]+',text) # print only the capitalized words
re.findall(r'[A-Za-z]+',text) # only letters, both capitalized nor lower case
re.findall(r'[A-Z][a-z]+',text) # one capitalized character followed by one or more lower case character

# get course abbreviations
re.findall(r'[A-Z]{3}',text) # exactly 3 capitalized characters placed together
re.findall(r'[A-Z]{2,}',text) # more than 1 (starting from 2) capitalized characters are placed together

# more about the [A-Za-z0-9] range
import re
text = "abcdefca"
re.findall(r"[a-c]+",text) # only get abc
text = "abcdef12aaa345"
re.findall(r"[a-c0-3]+",text)

# capturing
# obtain the corresponding abbreviations of a given course number
text = "101 COM    Computers 205 MAT   Mathematics 89 ENG   English"
re.findall(r'205 [A-Z]+',text)
re.findall(r'205 ([A-Z]+)',text) # obtain name of the course 205. "205 " matches exactly the 205 and a space, what is inside matches one or more capitalized characters.
re.findall(r'89 ([A-Z]+)',text) # similarly, obtain the course name of course 89

# Capturing everything using 'lazy' and 'greedy' quantifiers
text = "my daughter is 2 years old and my son is 3 years old"
lazy_match = re.findall(r"is (.*?) years old", text)  # Lazy match (minimal match)
greedy_match = re.findall(r"is (.*) years old", text)  # Greedy match (maximal match)
print("Lazy Match:", lazy_match)  
print("Greedy Match:", greedy_match) 

# multiple capturing grouping
text = "John is 25 years old and Bob is 30 years old."
matches = re.findall(r"(\w+) is (\d+) years old", text)
print(matches)  

# parenthesis
text = "(510)772-8823 is a phone number"
re.findall(r"\(\d+\)\d+-\d+",text)  # () has special meaning in regex engine, adding \ in the front let regex engine treat it as literal ()

# now what if you only want to extract the area code as well?
re.findall(r"\((\d+)\)\d+-\d+",text) # parenthesis outside of capturing
re.findall(r"(\(\d+\))\d+-\d+",text) # parenthesis inside of capturing

# non-capturing grouping
# obtain course with names such as MgMt (multiple repetition of [A-Z][a-z]+).
text = "MgMt 330, ITM 336, MkTgSci 447"
re.findall(r"(?:[A-Z][a-z]+)+",text)

# reference
# obtain all characters that appear more than two times consecutively
text = "wwwwhattt a daaay!!!!!!" 
re.findall(r'(.)\1{2,}',text) # \\1 refers to the first captured content, and then repeat it 2 times.
re.findall(r'(\w)\1{2,}',text) # only letters 

# find the strings that start and end with the same substring.
lst = ['123321','BAN123BAN','BAN675ITM','ITM330ITM']
[s for s in lst if re.findall(r'^([A-Za-z0-9]+).*\1$',s)]
# note that the falsy values in python is "", [], None, {}, (), and 0

# when we have multiple captures, we can use \\1 \\2 \\3 to refer to different captured items
text = "1ww1"
print(re.findall(r'(\d)(\w)\2\1',text))
	
# matching words with repeated letters
text = "John ate an apple and an egg"
import nltk
tokens = nltk.word_tokenize(text)
[i for i in tokens if re.findall(r'[A-Za-z]*([A-Za-z])\1[A-Za-z]*',i)]

# lookahead/lookbehind assertion
text = ["562CAD", "562USD", "155POUND"]
[i for i in text if re.findall(r'\d+(?=USD)',i)] # look ahead assertion, only find numbers followed by USD.

text = "The 2025 model is priced at $2026"
re.findall(r'(?<=\$)\d+', text) # look behind assertion, only find numbers that are dollars

# find out all vowels in the word
import re
text = 'we are taking text mining class'
vowel = re.findall(r'[aeiou]', text)

# find words with consequtive vowels
text = "let's take a break"
[w for w in nltk.word_tokenize(text) if re.findall("r[aeiou]{2,}",w)]

# building a stemmer with regular expression
# capturing both stem and suffix
import re
def stem(word):
    suffix = re.findall(r'^(.*)(ing|ly|ed|ious|ies|ive|es|s|ment)$', word)
    stem, suffix = suffix[0]
    return suffix, stem
print(stem('processing'))

# re.match
# re.match check the existence of a pattern from the start of a string
import re
text = "101 COM    Computers 205 MAT   Mathematics 89 ENG   English"
pattern = r'\d{1,3}\s[A-Z]+' 
re.match(pattern,text)
# only print the first match, the later ones such as 205 MAT is not returned
x = re.match(pattern,text)
print(x.group()) 
print(x.span()) 
print(x.start())
print(x.end())

# re.search check the existence of a pattern from anywhere of a string
pattern = r'\d{1,3}\s[A-Z]+'
text = "1010 COM    Computers 101 MAT   Mathematics" #swith the numbers
print(re.match(pattern, text)) # after swiching the numbers, it returns a "none", since match function always start from the 1st character.
print(re.search(pattern, text)) # no problem with search, start counting from the 2nd character.

# an corpus about online chatting
import nltk
posts = nltk.corpus.nps_chat.posts()
words = nltk.corpus.nps_chat.words() # nps is Naval Postgraduate School 

# obtain certain online chatting phrase pattern
import nltk
import re
words = nltk.corpus.nps_chat.words()
words = set(w for w in words)
[w for w in words if re.search(r'^[0-9]+\.[0-9]+$', w)] # search for decimal numbers, ^[0-9]+(?:\.[0-9]+)?$ for whole numbers and decimal numbers as well. Is this correct ? ^[0-9]+\.?[0-9]*$
[w for w in words if re.search(r'^[0-9]{4}$', w)] # search for years
[w for w in words if re.search(r'^[a-z]{,5}-[a-z]{2,3}$', w)] # search for hyphen connected words
[w for w in words if re.search(r'^[a-z]+(?:-[a-z]+)+$', w)] # hyphen connected words with arbitrary number of hyphens

# obtain strings inside quotations
import re
text = '"Python", "PHP", "Java", HTML'
re.findall(r'"(.*?)"', text)

# case insensitive replacement
import re
text = "PhP Exercises, pHp, PHp" 
re.sub(r"[Pp][Hh][Pp]","PHP",text)

# abbreviations, e.g. U.S.A. or  U.S. 
import re
text = 'U.S.A. is U.S.'
re.findall(r'(?:[A-Z]\.)+',text)

# currency
text = 'the stock price $12.56. Tomorrow it will be $13'
re.findall(r'\$\d+(?:\.\d+)?',text)

# percentage
text = 'the return on this stock is 12.5%. Tomorrow it will be 13%'
re.findall(r'\d+(?:\.\d+)?%',text)

# remove lower case letters
import re
str1 = 'DifFpsRFDSfosf'
remove_lower = lambda text: re.sub(r'[a-z]', '', text)
result =  remove_lower(str1)
result

# remove words of a given length
text = "the midterm exam is going to be easy"
length_limit = 3
# remove words with only 1 to 3 characters
shortword = re.compile(r'\s\b\w{1,%d}\b' % length_limit) # \\b matches boundary of words, this is zero-length match
shortword.sub('', text)
# note that we cannot use pattern \s\\b\w{1,%d}\\b\s since the last \s will consume the space before the "be", and "be" will not be found

# insert spaces before capitalized letters, e.g., CapitalWords -> Capital Words
import re
def insert_space(w):
  return re.sub(r"(\w)([A-Z])", r"\1 \2", w)
insert_space("Capitalwords")
insert_space("CapitalWords")
	
# get the start index of any numbers
import re
text = "I have been to this place 20 times, each time I spent more than 10 dollars"
for i in re.finditer(r"\d+", text):
    print(i.group())
    print(i.start())
    print(i.end())
    print(i.span())
    print("Number Index:", i.start())
	
# check if a password is legal, i.e., containing at least one lower case letter, one upper case letter, one digit, one special characters, and at least 8 characters
text = "12312312331Ac*2"
print("legal" if re.findall('^(?=.*[a-z])(?=.*[A-Z])(?=.*\W)(?=.*\d).{8,}',text) else "illegal") # all the lookadead assertion check if there are certain patterns anywhere after.

# checking the email address
text = "peng.xie@csueastbay.horizon.edu"
print("good" if re.findall('^[a-zA-Z0-9\._-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+$',text) else "no good")

# extract all kinds of dates
def extract_life_event_dates(text):
    month_pattern = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|" \
                    r"January|February|March|April|May|June|July|August|" \
                    r"September|October|November|December)"
    
    # Match "June 2023", "Sep 2016"
    month_year = rf"\b{month_pattern}\s+\d{{4}}\b"
    
    # Match standalone years like 1998, 2021
    year_only = r"\b\d{4}\b"
    
    dates = []
    dates += re.findall(month_year, text)
    dates += re.findall(year_only, text)
    
    return dates

text = "I graduated in 2021 and got married in June 2023."
print(extract_life_event_dates(text))

# measuring formality of a writing by detecting informal phrases

import re

def formality_score(text):
    contractions = len(re.findall(r"\b(can't|don't|won't|n't|'re|'ve|'ll|'d)\b", text))
    slang = len(re.findall(r"\b(lol|omg|btw|brb|tho)\b", text, flags=re.I))
    punct_repeats = len(re.findall(r'([!?])\1+', text))
    all_caps = len(re.findall(r'\b[A-Z]{2,}\b', text))

    score = contractions + slang + all_caps
    return score/len(text)

text1 = "omg I can't believe this lol!!!"
text2 = "I cannot believe the results of this experiment."
print(formality_score(text1))
print(formality_score(text2))