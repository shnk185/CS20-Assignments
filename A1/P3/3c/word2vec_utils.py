# Counter is a dict with keys items and values their counts
from collections import Counter
import random
import os
import sys
sys.path.append('..')
import zipfile

import numpy as np
# library to download files
from six.moves import urllib
import tensorflow as tf

import utils

def read_data(file_path):
    """ Read data into a list of tokens
    There should be 17,005,207 tokens
    """
    # Open zipfile
    with zipfile.ZipFile(file_path) as f:
        # f.namelist[0] gets first file in archive, f.read reads it,
        # tf.compat.as_str convert input to string and .split makes it a list
        words = tf.compat.as_str(f.read(f.namelist()[0])).split()
    return words

def build_vocab(words, vocab_size, visual_fld):
    """ Build vocabulary of VOCAB_SIZE most frequent words and write it to
    visualization/vocab.tsv
    """
    # make directory
    utils.safe_mkdir(visual_fld)
    # open VISUALIZATION/vocab.tsv
    file = open(os.path.join(visual_fld, 'vocab.tsv'), 'w')

    # create a dictionary
    dictionary = dict()
    # add UNK with count -1 to vocab
    count = [('UNK', -1)]
    index = 0
    # extend vocab by vocab_size-1 most common words
    count.extend(Counter(words).most_common(vocab_size - 1))

    # add words and indexes to dictionary
    for word, _ in count:
        # add word and their index to dictionary
        dictionary[word] = index
        index += 1
        # write the word to vocab.tsv
        file.write(word + '\n')

    # create index_dictionaty with indexes as keys and words as values
    index_dictionary = dict(zip(dictionary.values(), dictionary.keys()))
    # close vocab.tsv
    file.close()
    # return both dictionary and index_dictionary
    return dictionary, index_dictionary


# gives the corresponding index for word,
# if the words exists in the vocabulary of size
# vocab_size (most common words)
def convert_words_to_index(words, dictionary):
    """ Replace each word in the dataset with its index in the dictionary """
    return [dictionary[word] if word in dictionary else 0 for word in words]

# generate samples according to cbow model
def generate_sample(index_words, context_window_size):
    """ Form training pairs according to the skip-gram model. """
    # here context_window _size is skip_window in main, which is specified one there
    # we are using enumerate to automatically get word indexes in the list
    for index, center in enumerate(index_words):
        # get a random number from 1 to context window size
        context = random.randint(1, context_window_size)
        # get a random target before the center word
        # for the current window size yield all pairs of center and target words
        for target in index_words[max(0, index - context): index]:
            yield target, center
        # get a random target after the center wrod
        for target in index_words[index + 1: index + context + 1]:
            yield target, center

def most_common_words(visual_fld, num_visualize):
    """ create a list of num_visualize most frequent words to visualize on TensorBoard.
    saved to visualization/vocab_[num_visualize].tsv
    """
    # read num visualize number of words from vocab.tsv
    words = open(os.path.join(visual_fld, 'vocab.tsv'), 'r').readlines()[:num_visualize]
    # create a list of the words
    words = [word for word in words]
    # write these number of words to another file called vocab_num_visualize.tsv
    file = open(os.path.join(visual_fld, 'vocab_' + str(num_visualize) + '.tsv'), 'w')
    for word in words:
        file.write(word)
    file.close()

def batch_gen(download_url, expected_byte, vocab_size, batch_size,
                skip_window, visual_fld):
    # set local destination of dataset file
    local_dest = 'data/text8.zip'
    # download text8.zip
    utils.download_one_file(download_url, local_dest, expected_byte)
    # read this data
    # this will give a list of all word in text8
    words = read_data(local_dest)
    # take the dictionary from build vocab (word->index)
    # discard index_dictionary (index->word)
    dictionary, _ = build_vocab(words, vocab_size, visual_fld)
    # convert all the words to indexes, assign 0 if dne in most common words
    index_words = convert_words_to_index(words, dictionary)
    # delete object words
    del words           # to save memory
    # generate samples from this "indexified" text8
    single_gen = generate_sample(index_words, skip_window)

    while True:
        # create a batch size no of cols vector, with rows unspecified
        # this is essentially a 1 d vector
        context_batch = np.zeros(batch_size, dtype=np.int32)
        # create target batch with batch_size no of of rows and 1 col
        target_batch = np.zeros([batch_size, 1])
        # fill zeros with corresponding values
        for index in range(batch_size):
            context_batch[index], target_batch[index] = next(single_gen)
        # multi return the batch
        yield context_batch, target_batch
