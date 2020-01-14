import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import time

import numpy as np
import tensorflow as tf
from math import ceil

import utils

class TranslateLinearTransform(object):
    def __init__(self):
        self.lr = 1e-3
        self.gstep = tf.get_variable('gstep', dtype=tf.int32, initializer=tf.constant(0))
        self.en = utils.load_vectors('en.vec')
        self.es = utils.load_vectors('es.vec')
        self.batch_size = 16
        self.batch_size_test = 100
        self.skip_step = 500
        self.size = 2124
        self.size_test = 235
        self.en_vec = tf.get_variable('en_vec', dtype=tf.float32,initializer=tf.constant(list(self.en.values())))

    def get_data(self):
        with tf.name_scope('data'):
            train_data = utils.get_data('word_transform/train.vocab', self.batch_size, self.en, self.es)
            test_data = utils.get_data('word_transform/eval.vocab', self.batch_size_test, self.en, self.es)

            iterator = tf.data.Iterator.from_structure(train_data.output_types,
                                                    train_data.output_shapes)
            self.input, self.output = iterator.get_next()

            self.train_init = iterator.make_initializer(train_data)
            self.test_init = iterator.make_initializer(test_data)

    def inference(self):
        with tf.name_scope('inference'):
            W = tf.get_variable('transformation_matrix', dtype=tf.float32, shape=(300,300), initializer=tf.truncated_normal_initializer())
            self.trans = tf.matmul(W, tf.transpose(self.input))

    def loss(self):
        with tf.name_scope('loss'):
            self.loss = tf.reduce_mean(tf.reduce_sum(tf.math.square(self.trans - tf.transpose(self.output)), 1))


    def optimize(self):
        self.opt = tf.train.AdamOptimizer(self.lr).minimize(self.loss,
                                                    global_step=self.gstep)

    def summary(self):
        with tf.name_scope('summaries'):
            tf.summary.scalar('loss', self.loss)
            #tf.summary.scalar('top1_accuracy', self.top1)
            #tf.summary.scalar('top5_accuracy', self.top5)
            self.summary_op = tf.summary.merge_all()

    def evaluate(self):
        # create a buffer for top 5 translations, which have the most cosine similarity with raw translated vector
        #self.buffer = tf.get_variable('buffer', shape=(5,300), dtype=tf.float32, initializer=tf.zeros_initializer())
        # to hold the similarity between words and translated vector
        #self.vals = tf.Variable((float('inf'),float('inf'), float('inf'), float('inf'), float('inf')), dtype=tf.float32)
        #self.vals = tf.Variable((0.,0.,0.,0.,0.), dtype=tf.float32)
        self.top1 = tf.get_variable('top1', initializer=tf.constant(0))
        self.top5 = tf.get_variable('top5', initializer=tf.constant(0))

        # placeholder for current english word being checked as a possible translation
        #self.vector = tf.placeholder(dtype=tf.float32, shape=(300,1))
        #self.raw_trans = tf.placeholder(dtype=tf.float32, shape=(300,self.batch_size_test))
        self.raw_trans = tf.placeholder(dtype=tf.float32, shape=(300,None))
        self.raw_output = tf.placeholder(dtype=tf.float32, shape=(300, None))

        #diff = tf.reduce_sum(tf.abs(self.trans - self.vector))
        # normalizing both the translation and possible translation vector to compute cosine similarity
        trans_normalized = tf.nn.l2_normalize(self.raw_trans, axis=0)
        # DEBUG
        #self.trans_normalized = trans_normalized


        vector_normalized = tf.nn.l2_normalize(self.en_vec, axis=1)
        # DEBUG
        #self.vector_normalized = vector_normalized

        cosine_similarity = tf.matmul(vector_normalized, trans_normalized)

        self.test_cosine_similarity = cosine_similarity

        # dims (100, 1) ie (tc, k)
        self.top1_values, self.top1_indices = tf.nn.top_k(tf.transpose(cosine_similarity), k=1)
        # dims (100, 5) ie (tc, k)
        self.top5_values, self.top5_indices = tf.nn.top_k(tf.transpose(cosine_similarity), k=5)

        output_trans = tf.transpose(self.raw_output)

        top1_gr = tf.gather_nd(self.en_vec, indices=self.top1_indices, name='top1_indexed')
#        top1_eq = tf.reduce_all(tf.equal(top1_gr, tf.transpose(self.raw_output)), axis=1)
        top1_eq = tf.reduce_all(tf.equal(top1_gr, output_trans), axis=1)
        top1_batch = tf.reduce_sum(tf.where(top1_eq, tf.fill(tf.shape(top1_eq), 1), tf.fill(tf.shape(top1_eq), 0)))
        self.top1_upd = self.top1.assign_add(top1_batch)

        top5_indices1 = tf.gather(self.top5_indices, 0, axis=1)
        top5_indices2 = tf.gather(self.top5_indices, 1, axis=1)
        top5_indices3 = tf.gather(self.top5_indices, 2, axis=1)
        top5_indices4 = tf.gather(self.top5_indices, 3, axis=1)
        top5_indices5 = tf.gather(self.top5_indices, 4, axis=1)

        top5_values1 = tf.gather(self.en_vec, top5_indices1)
        top5_values2 = tf.gather(self.en_vec, top5_indices2)
        top5_values3 = tf.gather(self.en_vec, top5_indices3)
        top5_values4 = tf.gather(self.en_vec, top5_indices4)
        top5_values5 = tf.gather(self.en_vec, top5_indices5)

        top5_eq1 = tf.reduce_all(tf.equal(top5_values1, output_trans), axis=1)
        top5_eq2 = tf.reduce_all(tf.equal(top5_values2, output_trans), axis=1)
        top5_eq3 = tf.reduce_all(tf.equal(top5_values3, output_trans), axis=1)
        top5_eq4 = tf.reduce_all(tf.equal(top5_values4, output_trans), axis=1)
        top5_eq5 = tf.reduce_all(tf.equal(top5_values5, output_trans), axis=1)

        top5_eq_1_2 = tf.logical_or(top5_eq1, top5_eq2)
        top5_eq_3_4 = tf.logical_or(top5_eq3, top5_eq4)
        top5_eq_12_34 = tf.logical_or(top5_eq_1_2, top5_eq_3_4)
        top5_eq = tf.logical_or(top5_eq_12_34, top5_eq5)

        top5_batch = tf.reduce_sum(tf.where(top5_eq, tf.fill(tf.shape(top5_eq), 1), tf.fill(tf.shape(top5_eq), 0)))
        self.top5_upd = self.top5.assign_add(top5_batch)

        #self.test2 = tf.multiply(trans_normalized[0], vector_normalized)
        # note that trans_normalized[0] is used as trans normalized id of form [[one vector]]
        #sim = tf.reduce_sum(tf.multiply(trans_normalized[0], vector_normalized))
        #sim = tf.multiply(trans_normalized, vector_normalized)
        #self.test_sim = sim

        # get the least value of the current cosine similarities
        # max_val = tf.reduce_max(self.vals)
        #min_val = tf.reduce_min(self.vals)
        #self.min_val = min_val
        # get the index of the min value
        # max_val_ind = tf.where(tf.equal(self.vals, max_val))
        #min_val_ind = tf.where(tf.equal(self.vals, min_val))

        # as above operation can give multiple indices where self.vals equals min_val, just take first value
        #ind = min_val_ind[0]
        #self.ind = ind


        #def f1():
            # if current vector is more similar to translated vector
            # change values in buffer
        #    return self.vector, sim
        #def f2():
            # else return the same values
        #    return self.buffer[ind[0]], self.vals[ind[0]]

        # save the returned values to use in assign op later
        # if more similar, replace current vector with least similar in buffer
        #b_t, v_t = tf.cond(sim > min_val, f1, f2)

        # assign ops to modify buffer and vals
        #self.buffer_assign = self.buffer[ind[0]].assign(b_t)
        #self.vals_assign = self.vals[ind[0]].assign(v_t)

        # find the most similar vector in buffer by considering
        # their cosine similarity
        #max_val = tf.reduce_max(self.vals)
        # find indices of all vectors with max similarity
        #max_val_ind = tf.where(tf.equal(self.vals, max_val))
        # save the first correct index
        #ind_max = max_val_ind[0]

        #top1_t = tf.cond(tf.equal(tf.math.count_nonzero(tf.equal(self.buffer[ind_max[0]], tf.transpose(self.output))), 300), lambda: tf.constant(1), lambda: tf.constant(0))
        #self.top1_upd = self.top1.assign_add(top1_t)

        #def f1(): return tf.constant(1)
        #def f2(): return tf.constant(0)
        #top5_t=tf.case({tf.equal(tf.math.count_nonzero(tf.equal(self.buffer[0],tf.transpose(self.output))),300):f1,tf.equal(tf.math.count_nonzero(tf.equal(self.buffer[1],tf.transpose(self.output))),300):f1,tf.equal(tf.math.count_nonzero(tf.equal(self.buffer[2],tf.transpose(self.output))),300):f1,tf.equal(tf.math.count_nonzero(tf.equal(self.buffer[3],tf.transpose(self.output))),300):f1,tf.equal(tf.math.count_nonzero(tf.equal(self.buffer[4],tf.transpose(self.output))),300):f1},default=f2,exclusive=True)
        #self.top5_upd = self.top5.assign_add(top5_t)

        #self.buffer_reset = tf.assign(self.buffer, tf.zeros_like(self.buffer, dtype=tf.float32))
        #self.vals_reset = tf.assign(self.vals, (0., 0., 0., 0., 0.))
        self.top1_reset = tf.assign(self.top1, tf.constant(0))
        self.top5_reset = tf.assign(self.top1, tf.constant(0))


    def eval_once(self, sess):
        sess.run([self.top1_reset, self.top5_reset])
        sess.run(self.test_init)
        ct = 0
        #acc_top1 = 0
        #acc_top5 = 0
        try:
            while True:
                #ct+=1
                #sess.run([self.buffer_reset, self.vals_reset])
                #sess.run([self.top1_reset,self.top5_reset])
                # [0] is used as output is of type [[[]*300]]
                #raw_trans = np.asarray(sess.run([self.trans]))[0]
                #raw_trans, raw_output = sess.run([self.output, self.trans])
                #raw_trans = np.asarray(raw_trans)[0]
                raw_trans, raw_output = sess.run([self.trans, self.output])
                #print("#debug shape raw: ", raw_trans.shape)
                #print("#debug output_shape: ", raw_output.shape)
                #
                #print("#debug raw_trans : ", raw_trans[0])
                #print("#debug raw_trans shape : ", raw_trans.shape)
                #acc = 0
                #tc = 0
                #top1, tcs, top5_values, top5_indices = sess.run([self.top1_upd, self.test_cosine_similarity, self.top5_values, self.top5_indices], feed_dict={self.raw_trans:raw_trans, self.raw_output:np.transpose(raw_output)})
                top1, top5 = sess.run([self.top1_upd, self.top5_upd], feed_dict={self.raw_trans:raw_trans, self.raw_output:np.transpose(raw_output)})
                #top1 = sess.run([self.top1_upd], feed_dict={self.raw_trans:raw_trans})
                #acc += top1

                ct+=1
                print("#debug top1: ", top1)
                print("#debug top5: ", top5)
                #print("#debug top5: ", top5_indices)
                #print("#debug top5: ", top5)
                #print(tcs.shape)
                #print("#debug top5 indices: ", top5_indices)
                #for k in self.en.values():
                    #print(k)
                    #tc+=1
                    #print(tc)
                    #sess.run(tf.global_variables_initializer())
                    #min_val, index, b_a, v_a = sess.run([self.min_val, self.ind,self.buffer_assign, self.vals_assign], feed_dict={self.vector:k, self.raw_trans:raw_trans})
                    #sess.run([self.top1_upd, self.top5_upd])
                #    print("#v_a values: ", v_a)
                #    print("#index_value: ", index)
                #    print("#min_val: ", min_val)
                    #s = sess.run(self.test_sim, feed_dict={self.vector:k})
                    #print("#debug s", s)
                    #t, v = sess.run([self.trans_normalized, self.vector_normalized], feed_dict={self.vector:k})
                    # t is a col vector [[][][][][]*300]
                    #print("#debug t: ", t)
                    # v is a simple row vector [300 elems]
                    #print("#debug v: ", v)
                    #print(sess.run(self.vals))
                    #sess.run()
        except tf.errors.OutOfRangeError:
            pass
        print(ct)
        #print("#debug top1: ", acc)
        #print(tc)

        #print('Accuracy ', self.top1.eval())
        #print('Accuracy ', self.top5.eval())
        print("done")

    def build(self):
        self.get_data()
        self.inference()
        self.loss()
        self.optimize()
        self.evaluate()
        self.summary()

    def train_one_epoch(self, sess, saver, init, writer, epoch, step):
        start_time = time.time()
        sess.run(init)
        self.training = True
        total_loss = 0
        n_batches = ceil(self.size/self.batch_size)
        try:
            while True:
                t, _, l, summaries = sess.run([self.trans, self.opt, self.loss, self.summary_op])
                writer.add_summary(summaries, global_step=step)
                #print("#debug translation shape: ", t.shape)
                #print("#debug translation: ", t[0])
                if (step + 1) % self.skip_step == 0:
                    print('Loss at step {0}: {1}'.format(step, l))
                step += 1
                total_loss += l
        except tf.errors.OutOfRangeError:
            pass


        saver.save(sess, 'checkpoints/translate/translate', step)
        print('Average loss at epoch {0}:{1}'.format(epoch, total_loss/n_batches))
        print('Took: {0} seconds'.format(time.time() - start_time))
        #self.eval_once(sess)
        #print('Top1 accuracy at epoch {0}:{1}'.format(epoch, top1))
        #print('Top5 accuracy at epoch {0}:{1}'.format(epoch, top5))
        return step

    def train(self, n_epochs):
        utils.safe_mkdir('checkpoints')
        utils.safe_mkdir('checkpoints/translate')
        writer = tf.summary.FileWriter('./graphs/translate', tf.get_default_graph())

        with tf.Session() as sess:
            sess.run(tf.global_variables_initializer())
            saver = tf.train.Saver()
            ckpt = tf.train.get_checkpoint_state(os.path.dirname('checkpoints/translate/checkpoint'))
            if ckpt and ckpt.model_checkpoint_path:
                saver.restore(sess, ckpt.model_checkpoint_path)

            step = self.gstep.eval()

            #self.eval_once(sess)
            for epoch in range(n_epochs):
                step = self.train_one_epoch(sess, saver, self.train_init, writer, epoch, step)
            print("#debug: evaluating!")
            self.eval_once(sess)

        #self.eval_once(sess)
        writer.close()

if __name__ == '__main__':
    model = TranslateLinearTransform()
    model.build()
    print('#debug: model built!')
    #model.train(n_epochs=200)
    model.train(n_epochs=1)
