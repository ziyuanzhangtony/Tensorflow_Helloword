# import mnist dataset
import tensorflow as tf
import numpy as np

# Disable TensorFlow 2.x eager execution to use TF 1.x style code
tf.compat.v1.disable_eager_execution()

# Load MNIST dataset using TensorFlow 2.x API
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Preprocess data to match the old format
x_train = x_train.reshape(-1, 784).astype('float32') / 255.0
x_test = x_test.reshape(-1, 784).astype('float32') / 255.0

# Convert labels to one-hot encoding
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)

# Create a simple class to mimic the old mnist object
class MNISTData:
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
        self.num_examples = len(images)
        self.index_in_epoch = 0

    def next_batch(self, batch_size):
        start = self.index_in_epoch
        self.index_in_epoch += batch_size

        if self.index_in_epoch > self.num_examples:
            # Shuffle the data
            perm = np.arange(self.num_examples)
            np.random.shuffle(perm)
            self.images = self.images[perm]
            self.labels = self.labels[perm]
            # Start next epoch
            start = 0
            self.index_in_epoch = batch_size

        end = self.index_in_epoch
        return self.images[start:end], self.labels[start:end]

class MNIST:
    def __init__(self, train_images, train_labels, test_images, test_labels):
        self.train = MNISTData(train_images, train_labels)
        self.test = MNISTData(test_images, test_labels)

mnist = MNIST(x_train, y_train, x_test, y_test)


x  = tf.compat.v1.placeholder(tf.float32, [None, 784], name='x')
x_image = tf.reshape(x, [-1, 28, 28, 1])

y_ = tf.compat.v1.placeholder(tf.float32, [None, 10],  name='y_')

# define convolutional layers

# Convolutional layer 1
W_conv1 = tf.compat.v1.Variable(tf.compat.v1.truncated_normal([5, 5, 1, 32], stddev=0.1))
b_conv1 = tf.compat.v1.Variable(tf.constant(0.1, shape=[32]))

h_conv1 = tf.nn.relu(tf.nn.conv2d(x_image, W_conv1, strides=[1, 1, 1, 1], padding='SAME')+b_conv1)
h_pool1 = tf.nn.max_pool(h_conv1, ksize=[1, 2, 2, 1],
                        strides=[1, 2, 2, 1], padding='SAME')

# Convolutional layer 2
W_conv2 = tf.compat.v1.Variable(tf.compat.v1.truncated_normal([5, 5, 32, 64], stddev=0.1))
b_conv2 = tf.compat.v1.Variable(tf.constant(0.1, shape=[64]))

h_conv2 = tf.nn.relu( tf.nn.conv2d(h_pool1, W_conv2, strides=[1, 1, 1, 1], padding='SAME')  + b_conv2)
h_pool2 = tf.nn.max_pool(h_conv2, ksize=[1, 2, 2, 1],
                        strides=[1, 2, 2, 1], padding='SAME')

# Fully connected layer 1
h_pool2_flat = tf.reshape(h_pool2, [-1, 7*7*64])

W_fc1 = tf.compat.v1.Variable(tf.compat.v1.truncated_normal(([7 * 7 * 64, 1024]), stddev=0.1))
b_fc1 = tf.compat.v1.Variable(tf.constant(0.1, shape=[1024]))

h_fc1 = tf.nn.relu(tf.matmul(h_pool2_flat, W_fc1) + b_fc1)

# Dropout
# keep_prob  = tf.placeholder(tf.float32)
# h_fc1_drop = tf.nn.dropout(h_fc1, keep_prob)

# Fully connected layer 2 (Output layer)
W_fc2 = tf.compat.v1.Variable(tf.compat.v1.truncated_normal(([1024, 10]), stddev=0.1))
b_fc2 = tf.compat.v1.Variable(tf.constant(0.1, shape=[10]))

y = tf.nn.softmax(tf.matmul(h_fc1, W_fc2) + b_fc2, name='y')

# loss function
cross_entropy = tf.reduce_mean(-tf.reduce_sum(y_ * tf.math.log(y), axis=[1]))

correct_prediction = tf.equal(tf.argmax(y, 1), tf.argmax(y_, 1))
accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32), name='accuracy')

# Add TensorBoard summaries
tf.compat.v1.summary.scalar('loss', cross_entropy)
tf.compat.v1.summary.scalar('accuracy', accuracy)
tf.compat.v1.summary.histogram('weights_conv1', W_conv1)
tf.compat.v1.summary.histogram('weights_conv2', W_conv2)
tf.compat.v1.summary.histogram('weights_fc1', W_fc1)
tf.compat.v1.summary.histogram('weights_fc2', W_fc2)
merged_summary = tf.compat.v1.summary.merge_all()

# optimizer
train_step = tf.compat.v1.train.AdamOptimizer(1e-4).minimize(cross_entropy)

# Training steps
with tf.compat.v1.Session() as sess:
  # Create TensorBoard writer
  writer = tf.compat.v1.summary.FileWriter('./logs', sess.graph)

  sess.run(tf.compat.v1.global_variables_initializer())
  max_steps = 2000  # Reduced for faster demo
  for step in range(max_steps):
    batch_xs, batch_ys = mnist.train.next_batch(50)

    # Run training and collect summaries every 10 steps
    if (step % 10) == 0:
      summary, acc = sess.run([merged_summary, accuracy],
                               feed_dict={x: mnist.test.images, y_: mnist.test.labels})
      writer.add_summary(summary, step)
      if (step % 100) == 0:
        print(f'Step {step}, Accuracy: {acc:.4f}')

    sess.run(train_step, feed_dict={x: batch_xs, y_: batch_ys})

  # Final accuracy
  final_acc = sess.run(accuracy, feed_dict={x: mnist.test.images, y_: mnist.test.labels})
  print(f'Final Step {max_steps}, Accuracy: {final_acc:.4f}')

  writer.close()