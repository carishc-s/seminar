import re
import pymorphy3

morph = pymorphy3.MorphAnalyzer()
STOP_POS = {'PREP', 'CONJ', 'PRCL', 'INTJ'}

def lemmatize_and_clean(text):
    words = re.findall(r'[а-яёa-z]+', text.lower())
    
    lemmas = []
    for word in words:
        parsed_word = morph.parse(word)[0]
        if parsed_word.tag.POS not in STOP_POS:
            if parsed_word.normal_form not in  lemmas:
                   lemmas.append(parsed_word.normal_form)
            
    return lemmas

text = "Он держал книгу двумя руками, но в левой руке сжимал ключ."
print(lemmatize_and_clean(text))
