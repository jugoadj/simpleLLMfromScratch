"""
=============================================================================
BYTE PAIR ENCODING (BPE) TOKENIZER - Tokeniser Avancé pour LLMs
=============================================================================

CONCEPT FONDAMENTAL DU BPE :
----------------------------
Le Byte Pair Encoding est un algorithme de compression de données utilisé 
pour créer un vocabulaire efficace et compact. Contrairement au Simple 
Tokenizer qui utilise des mots entiers, le BPE peut:
- Réduire le vocabulaire en utilisant des sous-unités de mots (merges)
- Gérer les mots rares par décomposition en caractères ou sous-tokens
- Charger efficacement de nouveaux mots jamais vus en combinant les 
  sous-unités existantes

ALGORITHME BPE EN 4 ÉTAPES :
----------------------------
1. INITIALISATION : Commencer avec des CARACTÈRES individuels comme tokens
   Exemple: "hello" → ['h', 'e', 'l', 'l', 'o', '</w>']
   (Le '</w>' marque la fin d'un mot)

2. COMPTAGE : Compter toutes les paires adjacentes (bigrams) dans le corpus
   Exemple dans "hello": ('h','e')=1, ('e','l')=3, ('l','l')=1, ('l','o')=1

3. FUSION (MERGE) : Fusionner la paire la plus fréquente en un nouveau token
   Exemple: Si ('e','l') apparaît 1000 fois, la remplacer par un nouveau 
   token 'el'
   "hello" devient ['h', 'el', 'l', 'o', '</w>']

4. ITÉRATION : Répéter les étapes 2-3 jusqu'à atteindre la taille 
   désirée du vocabulaire

AVANTAGES DU BPE :
------------------
✓ Vocabulaire plus petit et plus efficace
✓ Tokens plus longs et plus significatifs qu'avec des caractères
✓ Capable de gérer les mots inconnus par fusion de sub-tokens
✓ Utilisé par GPT-2, GPT-3, BERT, etc.

EXEMPLE VISUEL :
----------------
Corpus initial: "hello hello world"

Étape 1 - Initialisation (tokens = caractères):
['h','e','l','l','o','</w>', 'h','e','l','l','o','</w>', 'w','o','r','l','d','</w>']

Étape 2 - Comptage des paires:
('l','l') = 2
('h','e') = 2
('e','l') = 4
('o','</w>') = 2
('l','o') = 2
('w','o') = 1
...
→ La paire la plus fréquente: ('e','l') = 4

Étape 3 - Fusion:
Remplacer toutes les ('e','l') par 'el'
['h','el','l','o','</w>', 'h','el','l','o','</w>', 'w','o','r','l','d','</w>']

Étape 4 - Réitération:
Nouvelle paire la plus fréquente: ('el','l') = 2
...et ainsi de suite

=============================================================================
"""

import urllib.request
import re
from collections import Counter, defaultdict

# Télécharger le texte brut
print("=" * 70)
print("1. TÉLÉCHARGEMENT DU CORPUS DE TEXTE")
print("=" * 70)

url = ("https://raw.githubusercontent.com/rasbt/"
       "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
       "the-verdict.txt")
file_path = "the-verdict.txt"
urllib.request.urlretrieve(url, file_path)

with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

print(f"✓ Texte chargé avec succès ({len(raw_text)} caractères)")
print(f"Aperçu: {raw_text[:100]}...\n")


# =============================================================================
# ÉTAPE 1 : INITIALISATION DU VOCABULAIRE (CARACTÈRES INDIVIDUELS)
# =============================================================================
print("=" * 70)
print("2. INITIALISATION : CONVERSION EN CARACTÈRES")
print("=" * 70)

def preprocess_text_for_bpe(text):
    """
    Prétraite le texte pour BPE en :
    1. Nettoyant et normalisant
    2. Divisant en mots
    3. Encodant chaque mot en caractères avec marqueur de fin '</w>'
    """
    # Nettoyage basique
    text = text.lower()
    text = re.sub(r'([,.:;?!"\'-])', r' \1 ', text)
    
    # Division en mots
    words = text.split()
    
    # Encodage: chaque mot devient une liste de caractères + marqueur de fin
    encoded_words = []
    for word in words:
        if word:  # Ignorer les mots vides
            encoded_word = tuple(list(word) + ['</w>'])
            encoded_words.append(encoded_word)
    
    return encoded_words

# Prétraiter le texte
encoded_words = preprocess_text_for_bpe(raw_text)
print(f"✓ Texte divisé en {len(encoded_words)} mots")

# Afficher quelques exemples
print("\nExemples de mots encodés (caractères + </w>):")
for i, word in enumerate(encoded_words[:5]):
    print(f"  {i+1}. {word}")

# Créer le vocabulaire initial (tous les caractères uniques)
initial_vocab = set()
for word in encoded_words:
    initial_vocab.update(word)

initial_vocab = sorted(list(initial_vocab))
print(f"\n✓ Vocabulaire initial = {len(initial_vocab)} caractères uniques")
print(f"  Premier alphabet: {initial_vocab[:20]}\n")


# =============================================================================
# ÉTAPE 2-3 : ALGORITHME BPE (FUSION ITÉRATIVE)
# =============================================================================
print("=" * 70)
print("3. ALGORITHME BPE : FUSION ITÉRATIVE DES PAIRES")
print("=" * 70)

def get_stats(encoded_words):
    """
    Compte la fréquence de toutes les paires adjacentes (bigrams).
    
    Retourne : dictionnaire {(token1, token2): fréquence}
    """
    pairs = defaultdict(int)
    for word in encoded_words:
        # Pour chaque mot, compter les paires adjacentes
        for i in range(len(word) - 1):
            pair = (word[i], word[i+1])
            pairs[pair] += 1
    return pairs

def merge_pair(encoded_words, pair, new_token):
    """
    Fusionne la paire spécifiée en un nouveau token dans tous les mots.
    
    Exemple: pair=('e','l'), new_token='el'
    ['h','e','l','l'] → ['h','el','l']
    """
    new_words = []
    for word in encoded_words:
        # Reconstruire le mot en remplaçant la paire par le nouveau token
        i = 0
        new_word = []
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i+1]) == pair:
                new_word.append(new_token)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        new_words.append(tuple(new_word))
    return new_words

# Paramètres BPE
num_merges = 50  # Nombre de fusions à effectuer
merge_history = []  # Historique des fusions

print(f"Configuration: {num_merges} itérations de fusion\n")
print("Affichage des 10 premières étapes:\n")

current_words = encoded_words
for merge_step in range(num_merges):
    # Étape 1 : Compter les paires
    pairs = get_stats(current_words)
    
    if not pairs:
        print("Pas de paires trouvées, arrêt.")
        break
    
    # Étape 2 : Trouver la paire la plus fréquente
    most_frequent_pair = max(pairs, key=pairs.get)
    most_frequent_count = pairs[most_frequent_pair]
    
    # Créer le nouveau token
    new_token = "".join(most_frequent_pair)
    merge_history.append((most_frequent_pair, new_token))
    
    # Afficher les détails pour les 10 premières itérations
    if merge_step < 10:
        print(f"Étape {merge_step+1:2d}: Pair {most_frequent_pair} (fréquence: {most_frequent_count:4d})")
        print(f"           → Nouveau token: '{new_token}'")
        print(f"           Exemple: {current_words[0]}")
    
    # Étape 3 : Fusionner la paire
    current_words = merge_pair(current_words, most_frequent_pair, new_token)
    
    if merge_step < 10:
        print(f"           Après fusion: {current_words[0]}\n")

print(f"... (étapes 11-{num_merges} supprimées pour la clarté)\n")

# Construire le vocabulaire final
vocab = set()
for word in current_words:
    vocab.update(word)
vocab = sorted(list(vocab))

print(f"✓ Vocabulaire final = {len(vocab)} tokens")
print(f"  Exemples de nouveaux tokens créés: {vocab[-20:]}\n")


# =============================================================================
# CLASSE : BPETokEnizer
# =============================================================================
print("=" * 70)
print("4. IMPLÉMENTATION DE LA CLASSE BPETokenizer")
print("=" * 70)

class BPETokenizer:
    """
    Tokenizer utilisant Byte Pair Encoding pour une compression et 
    une représentation efficace du texte.
    """
    
    def __init__(self, merge_history):
        """
        Initialise le tokenizer avec l'historique des fusions BPE.
        
        Args:
            merge_history: Liste des tuples ((token1, token2), new_token)
        """
        self.merge_history = merge_history
        
    def encode(self, text):
        """
        Encode du texte en tokens BPE.
        
        Processus:
        1. Convertir le texte en caractères + </w>
        2. Appliquer toutes les fusions dans l'ordre
        3. Retourner la liste des tokens
        """
        # Étape 1: Prétraitement
        text = text.lower()
        text = re.sub(r'([,.:;?!"\'-])', r' \1 ', text)
        words = text.split()
        
        # Étape 2: Initialisation (caractères par mot)
        encoded_words = []
        for word in words:
            if word:
                encoded_word = list(word) + ['</w>']
                encoded_words.append(tuple(encoded_word))
        
        # Étape 3: Appliquer les fusions dans l'ordre
        for (token1, token2), new_token in self.merge_history:
            new_words = []
            for word in encoded_words:
                i = 0
                new_word = []
                while i < len(word):
                    if i < len(word) - 1 and (word[i], word[i+1]) == (token1, token2):
                        new_word.append(new_token)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                new_words.append(tuple(new_word))
            encoded_words = new_words
        
        # Étape 4: Aplatir et retourner les tokens
        tokens = []
        for word in encoded_words:
            tokens.extend(word)
        
        return tokens
    
    def decode(self, tokens):
        """
        Décode une liste de tokens BPE en texte.
        
        Processus:
        1. Joindre les tokens
        2. Remplacer </w> par des espaces
        3. Nettoyer la ponctuation
        """
        text = "".join(tokens)
        text = text.replace('</w>', ' ')
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Ajuster la ponctuation
        text = re.sub(r'\s+([,.:;?!"\'-])', r'\1', text)
        
        return text


print("✓ Classe BPETokenizer créée avec succès\n")


# =============================================================================
# EXEMPLES D'UTILISATION
# =============================================================================
print("=" * 70)
print("5. EXEMPLES D'UTILISATION DU BPE TOKENIZER")
print("=" * 70)

# Créer une instance du tokenizer
tokenizer = BPETokenizer(merge_history)

# Exemple 1 : Texte simple
print("\n--- Exemple 1: Texte Simple ---")
text1 = "Hello, world! How are you?"
tokens1 = tokenizer.encode(text1)
decoded1 = tokenizer.decode(tokens1)

print(f"Texte original    : {text1}")
print(f"Tokens BPE ({len(tokens1)}): {tokens1}")
print(f"Texte décodé      : {decoded1}")

# Exemple 2 : Texte plus long
print("\n--- Exemple 2: Texte Plus Long ---")
text2 = "The quick brown fox jumps over the lazy dog."
tokens2 = tokenizer.encode(text2)
decoded2 = tokenizer.decode(tokens2)

print(f"Texte original    : {text2}")
print(f"Tokens BPE ({len(tokens2)}): {tokens2}")
print(f"Texte décodé      : {decoded2}")

# Exemple 3 : Comparaison avec vocabulaire initial
print("\n--- Exemple 3: Comprendre la Compression ---")
text3 = "hello hello world"
tokens3 = tokenizer.encode(text3)

print(f"Texte: {text3}")
print(f"\nSi utilisation de CARACTÈRES seuls:")
chars_only = [c for c in text3 if c != ' '] + ['</w>'] * 3
print(f"  Tokens ({len(chars_only)}): {chars_only}")

print(f"\nAvec BPE (après {num_merges} fusions):")
print(f"  Tokens ({len(tokens3)}): {tokens3}")
print(f"  Compression: {len(chars_only)} → {len(tokens3)}")

# Exemple 4 : Afficher le vocabulaire apprenant
print("\n--- Exemple 4: Vocabulaire Apprenant ---")
print(f"Total de tokens dans le vocabulaire: {len(vocab)}")
print(f"\nLes 20 premiers tokens (caractères):")
print(f"  {vocab[:20]}")
print(f"\nLes 20 derniers tokens (fusions):")
print(f"  {vocab[-20:]}")

# Exemple 5 : Tokens et leurs origines
print("\n--- Exemple 5: Traçabilité des Fusions ---")
print(f"Historique des 5 premières fusions:")
for i, ((token1, token2), new_token) in enumerate(merge_history[:5], 1):
    print(f"  {i}. Fusion: ('{token1}', '{token2}') → '{new_token}'")

print(f"\nHistorique des 5 dernières fusions:")
for i, ((token1, token2), new_token) in enumerate(merge_history[-5:], num_merges-4):
    print(f"  {i}. Fusion: ('{token1}', '{token2}') → '{new_token}'")


# =============================================================================
# DÉMONSTRATION : AVANTAGES DU BPE
# =============================================================================
print("\n" + "=" * 70)
print("6. AVANTAGES PRATIQUES DU BPE")
print("=" * 70)

print("""
✓ VOCABULAIRE COMPACT
  - BPE avec 50 fusions vs caractères seuls
  - Chaque token encode plus d'information

✓ FLEXIBILITÉ AVEC MOTS INCONNUS
  - Mots non vus en entraînement = combinaison de sous-tokens
  - Pas besoin de token <|unk|> pour chaque mot nouveau
  
✓ EFFICACITÉ EN MÉMOIRE
  - Moins de tokens pour le même texte
  - Modèles plus compacts et rapides
  
✓ GÉNÉRALISATION
  - Sous-tokens partagent les motifs linguistiques
  - Mieux pour les langues morphologiquement riches

COMPARAISON:
  Simple Tokenizer (par mot): Slow for unknown words, fixed vocab
  BPE Tokenizer:              Unknown words = sub-token combinations
                              Adaptive vocabulary
""")

print("=" * 70)
print("FIN DE LA DÉMONSTRATION BPE")
print("=" * 70)
