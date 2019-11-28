""" Implementation in TensorFlow of the paper
A Neural Algorithm of Artistic Style (Gatys et al., 2016)

Created by Chip Huyen (chiphuyen@cs.stanford.edu)
CS20: "TensorFlow for Deep Learning Research"
cs20.stanford.edu

For more details, please read the assignment handout:
https://docs.google.com/document/d/1FpueD-3mScnD0SJQDtwmOb1FrSwo1NGowkXzMwPoLH4/edit?usp=sharing
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import time

import numpy as np
import tensorflow as tf

import load_vgg
import utils

# make directories for checkpoints and outputs
def setup():
    utils.safe_mkdir('checkpoints')
    utils.safe_mkdir('outputs')

# StyleTransfer class, it will contain our model and training/inference methods
class StyleTransfer(object):
    # constructor for this class
    # inputs are: content_img (to take content from)
    # style_img (to take style from)
    # img_width and img_height are the dimensions of expected
    # output image
    def __init__(self, content_img, style_img, img_width, img_height):
        '''
        img_width and img_height are the dimensions we expect from the generated image.
        We will resize input content image and input style image to match this dimension.
        Feel free to alter any hyperparameter here and see how it affects your training.
        '''
        # assign provided width and height to the object
        self.img_width = img_width
        self.img_height = img_height
        # resize the content and style images according to image dimensions
        # given for expected result image
        self.content_img = utils.get_resized_image(content_img, img_width, img_height)
        self.style_img = utils.get_resized_image(style_img, img_width, img_height)
        # generate the initial white noise image of expected dimension
        # this image is a convex combination of content image and white noises
        self.initial_img = utils.generate_noise_image(self.content_img, img_width, img_height)

        ###############################
        ## TO DO
        ## create global step (gstep) and hyperparameters for the model
        # layer from which we will calculate content loss
        self.content_layer = 'conv4_2'
        # layers from which we will calculate style loss
        self.style_layers = ['conv1_1', 'conv2_1', 'conv3_1', 'conv4_1', 'conv5_1']
        # content_w, style_w: corresponding weights for content loss and style loss
        # weights (alpha and beta) for the linear combination of both loss functions
        self.content_w = 0.01
        self.style_w = 3
        # style_layer_w: weights for different style layers. deep layers have more weights
        self.style_layer_w = [0.5, 1.0, 1.5, 3.0, 4.0]
        # global step, used to keep track of training and printing loss at regular intervals
        # also helpful when using checkpoints
        self.gstep =  tf.Variable(0, dtype=tf.int32,
                                    trainable=False, name='global_step')# global step
        # learning rate
        self.lr = 2.0
        ###############################

    # the common interface to style, content and output image
    def create_input(self):
        '''
        We will use one input_img as a placeholder for the content image,
        style image, and generated image, because:
            1. they have the same dimension
            2. we have to extract the same set of features from them
        We use a variable instead of a placeholder because we're, at the same time,
        training the generated image to get the desirable result.

        Note: image height corresponds to number of rows, not columns.
        '''
        with tf.variable_scope('input') as scope:
            # variable for input, with shape defined
            # in the constructor, initialized to zero
            self.input_img = tf.get_variable('in_img',
                                        shape=([1, self.img_height, self.img_width, 3]),
                                        dtype=tf.float32,
                                        initializer=tf.zeros_initializer())

    # method to load the vgg weights
    def load_vgg(self):
        '''
        Load the saved model parameters of VGG-19, using the input_img
        as the input to compute the output at each layer of vgg.

        During training, VGG-19 mean-centered all images and found the mean pixels
        to be [123.68, 116.779, 103.939] along RGB dimensions. We have to subtract
        this mean from our images.

        '''
        # creates the vgg model object with input as the variable
        # defined in create input
        self.vgg = load_vgg.VGG(self.input_img)
        # this method creates the vgg layers and loads them with pretrained weights
        self.vgg.load()
        # subtract the mean pixels of vgg training from content and style images
        self.content_img -= self.vgg.mean_pixels
        self.style_img -= self.vgg.mean_pixels

    # defines content loss for style transfer
    # P is the content representation of content image
    # F is the content representation of output imager
    def _content_loss(self, P, F):
        ''' Calculate the loss between the feature representation of the
        content image and the generated image.

        Inputs:
            P: content representation of the content image
            F: content representation of the generated image
            Read the assignment handout for more details

            Note: Don't use the coefficient 0.5 as defined in the paper.
            Use the coefficient defined in the assignment handout.
        '''
        ###############################
        ## TO DO
        # set the loss as an attribute
        #with tf.variable_scope('content_loss') as scope:
        #constant = 1 / (4 * P.shape[0] * P.shape[1] * P.shape[2]))
        constant = 1 / (4 * P.size)
        self.content_loss = tf.multiply(constant,tf.reduce_sum(tf.square(tf.subtract(F,P))))
        ###############################

    # return the gram matrix for F
    # N is the number of filters, or the depth of
    # the previous layer here
    # M is the activation map size for each filter
    def _gram_matrix(self, F, N, M):
        """ Create and return the gram matrix for tensor F
            Hint: you'll first have to reshape F
        """
        ###############################
        ## TO DO
        # we know gram matrix dimensions are NxM
        F_reshaped = tf.reshape(F, (M,N))
        #F_transposed = tf.matrix_transpose(F_reshaped, name='f_transpose')
        return tf.matmul(tf.transpose(F_reshaped), F_reshaped)
        ###############################
        ## TO DO
        '''F = tf.reshape(F, (M, N))
        return tf.matmul(tf.transpose(F), F)'''
        ###############################

        ###############################

    # method to compute style loss for a single layer
    # a is the feature representation of style image
    # g is the feature representation of generated image
    # we will then compute their gram matrices to get the
    # respective style representations after which we can compute the loss
    def _single_style_loss(self, a, g):
        """ Calculate the style loss at a certain layer
        Inputs:
            a is the feature representation of the style image at that layer
            g is the feature representation of the generated image at that layer
        Output:
            the style loss at a certain layer (which is E_l in the paper)

        Hint: 1. you'll have to use the function _gram_matrix()
            2. we'll use the same coefficient for style loss as in the paper
            3. a and g are feature representation, not gram matrices
        """
        ###############################
        ## TO DO
        N = a.shape[3]
        M = a.shape[1] * a.shape[2]
        #A = self._gram_matrix(a, N, M)
        a_gram = self._gram_matrix(a, N, M)
        g_gram = self._gram_matrix(g, N, M)
        #G = self._gram_matrix(g, N, M)
        return tf.reduce_sum((g_gram - a_gram) ** 2 / ((2 * N * M) ** 2))
        '''

        N = a.shape[3] # number of filters
        M = a.shape[1] * a.shape[2] # height times width of the feature map
        A = self._gram_matrix(a, N, M)
        G = self._gram_matrix(g, N, M)
        return tf.reduce_sum((G - A) ** 2 / ((2 * N * M) ** 2))'''
        ###############################
        ###############################

    # find the style loss considering multiple layer(s)
    def _style_loss(self, A):
        """ Calculate the total style loss as a weighted sum
        of style losses at all style layers
        Hint: you'll have to use _single_style_loss()
        """
        ###############################
        ## TO DO
        n_layers = len(A)
        E = [self._single_style_loss(A[i], getattr(self.vgg, self.style_layers[i])) for i in range(n_layers)]
        self.style_loss = sum([self.style_layer_w[i] * E[i] for i in range(n_layers)])
        ###############################

    # method to calculate both the losses and their total loss combination
    def losses(self):
        with tf.variable_scope('losses') as scope:
            with tf.Session() as sess:
                # this assigns the input in_img to content_img
                sess.run(self.input_img.assign(self.content_img))
                # as output is already generated in training, we just take
                # it's feature representation
                gen_img_content = getattr(self.vgg, self.content_layer)
                # will get content of content_img by getting output values
                # of conv4_2 which will also run all previous layers
                content_img_content = sess.run(gen_img_content)
            # get content loss
            self._content_loss(content_img_content, gen_img_content)

            with tf.Session() as sess:
                # assign style image to in_img
                sess.run(self.input_img.assign(self.style_img))
                # get the required style layer attributes and run them all
                style_layers = sess.run([getattr(self.vgg, layer) for layer in self.style_layers])
            # calculate style loss
            self._style_loss(style_layers)

            ##########################################
            ## TO DO: create total loss.
            ## Hint: don't forget the weights for the content loss and style loss
            # create total loss, considering alph and beta for their linear combination
            self.total_loss = self.content_w * self.content_loss + self.style_w * self.style_loss
            ##########################################

    # method to define optimizer
    def optimize(self):
        ###############################
        ## TO DO: create optimizer
        self.opt = tf.train.AdamOptimizer(self.lr).minimize(self.total_loss,
                                                            global_step=self.gstep)
        ###############################

    # create summary ops and merge them, to get nice summaries for tensorboard
    def create_summary(self):
        ###############################
        ## TO DO: create summaries for all the losses
        ## Hint: don't forget to merge them
        with tf.name_scope('summaries'):
            tf.summary.scalar('style loss', self.style_loss)
            tf.summary.scalar('content loss', self.content_loss)
            tf.summary.scalar('total loss', self.total_loss)
            self.summary_op = tf.summary.merge_all()
        ###############################

    # method to build the actual net, with losses for style transfer
    def build(self):
        # create the input variable
        self.create_input()
        # load the vgg net
        self.load_vgg()
        # define the losses
        self.losses()
        # load the optimizer
        self.optimize()
        # load summary ops
        self.create_summary()

    # method for training
    # n_iters TODO
    def train(self, n_iters):
        # TODO
        skip_step = 1
        with tf.Session() as sess:

            ###############################
            ## TO DO:
            ## 1. initialize your variables
            ## 2. create writer to write your graph
            ###############################
            sess.run(tf.global_variables_initializer())
            writer = tf.summary.FileWriter('./graphs/style_transfer', tf.get_default_graph())

            # assign white noise image to the network input
            sess.run(self.input_img.assign(self.initial_img))

            ###############################
            ## TO DO:
            ## 1. create a saver object
            ## 2. check if a checkpoint exists, restore the variables
            ##############################

            saver = tf.train.Saver()

            ckpt = tf.train.get_checkpoint_state(os.path.dirname('checkpoints/style_transfer/checkpoint'))
            if ckpt and ckpt.model_checkpoint_path:
                saver.restore(sess, ckpt.model_checkpoint_path)

            # get the initial step
            initial_step = self.gstep.eval()

            # save start time for time elapsed calculation
            start_time = time.time()
            # continue from global step to n_iters
            for index in range(initial_step, n_iters):
                # increase skip step if training iters have increased
                if index >= 5 and index < 20:
                    skip_step = 10
                elif index >= 20:
                    skip_step = 20

                # run optimizer
                # this is run to get the content of intial image
                # that is required for _content_loss
                # in losses method
                sess.run(self.opt)

                # save and add summaries at regular intervals (mod skip_step)
                if (index + 1) % skip_step == 0:
                    ###############################
                    ## TO DO: obtain generated image, loss, and summary
                    gen_image, total_loss, summary = sess.run([self.input_img, self.total_loss, self.summary_op])
                    ###############################
                    print(sess.run(self.style_loss))
                    # add back the mean pixels we subtracted before
                    gen_image = gen_image + self.vgg.mean_pixels
                    # add summary to the writer
                    writer.add_summary(summary, global_step=index)
                    print('Step {}\n   Sum: {:5.1f}'.format(index + 1, np.sum(gen_image)))
                    # print total loss
                    print('   Loss: {:5.1f}'.format(total_loss))
                    # print time elapsed
                    print('   Took: {} seconds'.format(time.time() - start_time))
                    start_time = time.time()

                    # save file to outputs/index.png
                    filename = 'outputs/%d.png' % (index)
                    utils.save_image(filename, gen_image)

                    # save variables to checkpoint
                    if (index + 1) % 20 == 0:
                        ###############################
                        ## TO DO: save the variables into a checkpoint
                        ###############################
                        saver.save(sess, 'checkpoints/style_transfer/style-transfer', index)


if __name__ == '__main__':
    # make directories for checkpoints and outputs
    setup()
    # set the content, style, and output image dimensions
    machine = StyleTransfer('content/deadpool.jpg', 'styles/starry_night.jpg', 333, 250)
    # build the style transfer net
    machine.build()
    # train the net for 300 iterations (here actually the image is trained)
    machine.train(300)
