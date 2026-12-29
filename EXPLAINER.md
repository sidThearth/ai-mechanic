# AI Mechanic Explained Clearly

## Part 1: The Project in Normal Terms

AI Mechanic is a project that listens to the sound of a machine and decides whether the machine sounds normal or whether something may be wrong with it.

You can understand the idea by thinking about a bike that you ride every day. Because you hear the bike so often, you know its normal sound very well. If one morning the bike starts making a new whine, a new click, a new thump, or a new hissing sound, you notice the change immediately, even if nobody taught you the name of the fault. You do not need to see the broken part first. The sound itself tells you that something has changed.

This project teaches a computer to do the same thing. The computer first listens to many examples of a healthy machine, and it learns what normal sounds like. After that, when it hears a new sound, it compares the new sound with the normal pattern that it learned. If the new sound is close to the normal pattern, the computer says that the machine sounds healthy. If the new sound is very different from the normal pattern, the computer raises an alarm and says that the machine may have a fault.

The important point is that the computer is not mainly trained to recognise named faults. It is trained to recognise normal behaviour, and then it flags anything that does not fit normal behaviour. This way of working is called anomaly detection, because an anomaly simply means something that does not fit the expected pattern.

This approach matters in real factories because healthy machine data is usually easy to collect, while fault data is rare and expensive. A factory may have thousands of hours of normal machine sound, but it may have very few recordings of each real fault, because faults are uncommon and because letting a machine break just to collect training data would be costly and dangerous. So a method that learns from normal data alone is much more practical than a method that needs many labelled examples of every fault.

The project also includes a blind listening test. In that test, you listen to ten machine sounds without being told which ones are normal and which ones are faulty. You make your own guess for each sound, and then the app shows your score next to the model score and the true answer for every clip. This makes the project easy to demo, because an interviewer can hear the problem, try the task personally, and then see how the model performs on the same task.

## Part 2: Why This Idea Was Chosen

This idea was chosen because it shows real machine learning thinking rather than another chatbot wrapper. Many student projects simply call an existing language model and display the answer, which does not prove that the builder understands data, features, models, evaluation, or failure analysis. This project is different because every important part had to be designed and measured.

The problem is also a genuine applied science problem. The input is messy real world signal data, the labels for faults are scarce, the cost of a missed fault is different from the cost of a false alarm, and the final system must make a decision that a human can act on. These are exactly the kinds of tradeoffs that appear in applied machine learning work.

The project is also measurable in an honest way. The model is tested on clips that it did not train on, and the results are reported with several metrics instead of one vague claim. The weak result for one fault type is reported openly, and the reason for that weakness is analysed. That honest failure analysis is valuable, because it shows scientific thinking rather than marketing.

Finally, the project is memorable in an interview. Audio can be played live, the blind test involves the interviewer directly, and the story is simple to tell in one minute while still opening the door to deep questions about signal processing, unsupervised learning, threshold selection, and evaluation.

## Part 3: The Full Pipeline in Simple Steps

The whole system works in five steps, and each step has a clear job.

Step one is data creation. Because the project does not download an external dataset, the machine sounds are generated in code. A normal clip is created to sound like a rotating machine, and a faulty clip is created by adding one fault sound on top of a normal machine sound.

Step two is feature extraction. The raw sound is a long list of numbers that describe air pressure over time, and that raw list is not a good direct input for the chosen model. So the sound is converted into eighty three numbers that describe the character of the sound, such as where its energy sits in frequency, how tonal or noisy it is, and how it changes over time.

Step three is model training. The model is shown only normal clips, and it learns the region of feature space where normal clips live.

Step four is scoring and decision. A new clip is converted into the same eighty three features, the model gives it an anomaly score, and the score is compared with a threshold. A score below the threshold means normal, and a score above the threshold means alarm.

Step five is evaluation and demo. The model is tested on held out clips with known answers, the metrics are calculated, and the Streamlit app lets a person generate a clip, upload a WAV file, take the blind test, and view the metrics.

## Part 4: The Data and How It Was Made

Each clip is one and a half seconds long, and the sample rate is sixteen thousand samples per second, which is written as 16 kHz. Sample rate means how many measurements of the sound wave are stored for every second of audio. A higher sample rate can capture higher pitched sounds, and sixteen thousand is enough to capture the fault sounds used in this project while keeping the files small.

A normal clip models a rotating machine such as a motor, a pump, or a fan. The main rotating shaft turns at a frequency between 45 Hz and 75 Hz, which means the shaft completes between forty five and seventy five rotations every second. A real rotating machine does not produce only one pure tone, because the shaft frequency also creates harmonics, which are tones at whole number multiples of the shaft frequency. For example, a shaft at 50 Hz also produces energy near 100 Hz, 150 Hz, and 200 Hz. The normal clip is therefore built as a stack of harmonics, and this is why the README calls it a harmonic stack.

The normal clip also includes amplitude modulation, which means the loudness rises and falls gently in a regular way as the machine rotates. It also includes band limited noise, which means background noise that exists only inside a certain frequency range rather than across all frequencies. These two ingredients stop the normal sound from being unrealistically clean, because a perfectly clean tone would make the task too easy and would teach the model the wrong lesson.

A faulty clip starts from the same kind of normal machine sound and then adds exactly one fault signature. The strength of the fault is randomised, so some faults are obvious and some faults are subtle. This random strength is important, because real faults also appear at many strengths, and a model that only catches loud obvious faults would not be very useful.

The first fault type is bearing whine. A damaged bearing can produce a high pitched tone, so this fault is created as a drifting tone between 2.2 kHz and 4.2 kHz. The word drifting means the pitch of the tone moves slightly over time instead of staying perfectly fixed, which makes it a little harder to catch with a single fixed frequency check.

The second fault type is imbalance. Imbalance happens when the rotating mass is not evenly distributed, so the machine receives a strong push once in every revolution. This fault is created as a strong low frequency thump that repeats at the shaft rate. As the results later show, this fault turned out to be the hardest one for the current features, and the reason is explained in the failure section of this document.

The third fault type is looseness. A loose part rattles, so this fault is created as irregular short clicks. The word irregular matters, because the clicks do not arrive in a perfectly regular rhythm, and that irregular timing is itself a clue that something is wrong.

The fourth fault type is cavitation. Cavitation happens in pumps when vapour bubbles form and collapse in the liquid, and it creates bursts of broadband noise. Broadband means the noise energy is spread across a wide range of frequencies instead of sitting at one pitch. This fault is created as bursts of that wide spread noise.

One more design choice protects the honesty of the whole project. Every clip is RMS normalised to a randomised level. RMS means root mean square, and it is a standard way to measure the average power or loudness of a signal. Normalising RMS means adjusting each clip so that its overall loudness sits at a chosen level, and randomising that level means faulty clips are not systematically louder than normal clips. Without this step, the model could cheat by learning the simple rule that louder means faulty, and the project would prove nothing. A test in the test suite asserts that loudness alone does not separate the classes, so this protection is checked automatically rather than merely claimed.

## Part 5: The Data Split and Why It Matters

The data is divided into three groups, and each group has a different job. This division is called a train, validation, and test split, and it exists so that the reported results measure generalisation, which means performance on new examples that the model has not seen before.

The training set contains 240 normal clips. Only normal clips are used for training, because the whole point of the method is to learn normal behaviour without needing fault examples. The model never sees a faulty clip during training.

The validation set contains 80 normal clips. These clips are not used to train the model, and they are not used for the final reported test results either. Their single job is to set the alarm threshold in a principled way, which is explained in the threshold section below.

The test set contains 160 clips, made of 80 normal clips and 80 anomalous clips. This is the only set used for the headline metrics, and the true labels of these clips are known, so every prediction can be marked right or wrong. The anomalous test clips are divided among the four fault types, with 19 bearing whine clips, 17 imbalance clips, 23 looseness clips, and 21 cavitation clips, which adds up to the 80 anomalous clips.

All three groups are generated with different random seeds. A seed is the starting number for the random number generator, so different seeds produce different specific clips even though they come from the same generation process. Using different seeds means the test clips are genuinely new sounds and not copies of training clips, so the model cannot score well simply by memorising the exact training examples.

This split design prevents a common beginner mistake. If the same clips were used for training and for reporting results, the score would look impressive but would say almost nothing about performance on new machines or new recordings. Keeping the test set separate is what makes the reported numbers meaningful.

## Part 6: Features, or Turning Sound Into Numbers

A feature is a number that describes one useful property of the input. Feature extraction means converting the raw input into a set of such numbers so that a model can work with them. In this project, every clip is converted into a fixed length vector of 83 features, which means every clip, whether normal or faulty, is described by exactly 83 numbers in exactly the same order. A fixed length description is necessary because the model needs to compare clips in the same feature space.

The first step inside feature extraction is framing. The clip is cut into many short overlapping windows called frames, and each frame is short enough that the sound inside it can be treated as roughly steady. For each frame, a Fourier transform is computed, which converts the sound wave into a spectrum. A spectrum tells you how much energy the sound has at each frequency, so it answers the question of which pitches are present and how strong each pitch is. Almost every feature in this project is computed from that spectrum.

The first group of features is the MFCCs, and there are 13 of them. MFCC stands for mel frequency cepstral coefficients. The mel scale is a frequency scale based on human hearing, because human ears are more sensitive to small differences at low frequencies than at high frequencies. A mel filterbank groups the spectrum into bands that follow this hearing based scale, the energy in each band is measured, a logarithm compresses the range of those energies, and a discrete cosine transform, which is shortened to DCT, compresses the result into a small set of coefficients. Those coefficients describe the overall shape of the spectrum, in a similar spirit to how the shape of a vocal tract shapes speech sounds. In this project the MFCCs are implemented from scratch with a mel filterbank and a DCT, and the popular librosa library is deliberately not used. Writing the MFCC code by hand proves understanding of the signal processing instead of only proving the ability to call a library function.

The second group of features is the delta MFCCs. A delta feature measures how a value changes over time, so delta MFCCs describe how the spectral shape is moving from frame to frame. This matters because some faults are defined by change rather than by a steady sound. A click, a burst, or a drifting whine all create movement in the spectrum, and delta features give the model a way to see that movement.

The third group of features describes the spectrum directly, and each one has a plain meaning. Spectral centroid is the centre of mass of the spectrum, and it tells you whether the sound is bright and high pitched or dark and low pitched. Spectral bandwidth tells you how widely the energy is spread around that centre, so it separates a narrow tone from a wide wash of noise. Spectral rolloff is the frequency below which most of the energy sits, commonly defined at eighty five percent of the total energy, and it tells you how far up the frequency range the sound meaningfully extends. Spectral flatness tells you whether the spectrum looks like a tone with sharp peaks or like flat noise with energy everywhere. Spectral entropy measures how random or spread out the spectrum is, using the same idea of entropy that appears in information theory, where a predictable signal has low entropy and an unpredictable signal has high entropy.

The fourth group of features is band energy ratios. These features measure what fraction of the total energy sits in different frequency bands, such as a low band, a middle band, and a high band. Ratios are used instead of raw energies so that the features describe the shape of the sound rather than its loudness, which connects back to the decision to stop loudness from being a shortcut. A bearing whine pushes energy into a high band, while an imbalance thump pushes energy into a low band, so band ratios give the model direct evidence about where the extra energy appeared.

The fifth group of features comes from the time domain signal itself. Zero crossing rate counts how often the wave crosses zero, and sounds with more high frequency content cross zero more often. RMS statistics describe the loudness level and how that level varies across the clip. Crest factor is the ratio of the peak level to the RMS level, and it describes how spiky the sound is. A steady hum has a low crest factor because its peaks are not much larger than its average, while clicks and bursts have a high crest factor because short loud peaks stand far above the average level.

Finally, each frame level feature is summarised across the whole clip by its mean and its standard deviation. The mean tells the model the typical value of that feature during the clip, and the standard deviation tells the model how much that feature varied during the clip. This pair is powerful because a fault may reveal itself either through an unusual average, such as a permanently brighter sound, or through unusual variation, such as occasional clicks that leave the average almost unchanged but raise the variation a lot.

## Part 7: The Model, IsolationForest

The model is an IsolationForest from scikit learn. To understand it, first understand the word isolation. In this context, isolating a data point means separating it from all the other data points by repeatedly cutting the feature space with random splits. Each split picks a random feature and a random cut value on that feature, and the data points are divided into those below the cut and those above the cut. This cutting process is repeated, and it forms a tree structure, which is why the method is related to decision trees.

The key insight is that normal points live in a crowded region, because normal clips resemble each other. Separating one normal point from its many similar neighbours takes many cuts, so the path through the tree is long. An anomalous point lives far away from the crowd, so only a few cuts are needed to separate it, and its path through the tree is short. The anomaly score is based on this average path length across many random trees, and the word forest simply means that many such trees are built and their results are combined. A short average path means the point was easy to isolate, which means it looks anomalous. A long average path means the point was hard to isolate, which means it looks normal.

This model fits the problem for three reasons. The first reason is that it is unsupervised, which means it does not need labelled fault examples, and it can be trained on normal clips alone. The second reason is that it works well on tabular feature vectors like the 83 numbers used here, and it does not need a huge dataset to behave sensibly. The third reason is that it is fast to train and fast to run, so the demo responds immediately when a clip is generated or uploaded.

The alternatives were considered and set aside for clear reasons. A supervised classifier such as a random forest trained on normal versus faulty labels would probably score higher on this synthetic data, but it would cheat on the real world constraint, because it assumes many labelled faults are available. A deep learning model such as an autoencoder, which learns to compress and reconstruct normal sound and then flags clips that reconstruct badly, is a strong future option, but it needs more data, more training time, and more careful tuning than this first version requires. IsolationForest is therefore the right first model, because it respects the scarce fault label constraint while staying simple, fast, and explainable.

## Part 8: The Threshold, or Where Normal Ends

The model does not directly output the words normal or faulty. It outputs an anomaly score, which is a number that says how unusual the clip looks. A decision rule is still needed to convert that score into an alarm or no alarm, and that rule is the threshold. If the score is above the threshold, the system raises an alarm. If the score is below the threshold, the system stays quiet.

The threshold is set at the 95th percentile of the anomaly scores of the 80 validation normal clips. A percentile describes position within a sorted list, so the 95th percentile is the score below which ninety five percent of the validation normal scores fall. In plain terms, the threshold is placed near the top of the normal score range, so that only about five percent of normal clips are expected to cross it and cause a false alarm.

This choice makes the tradeoff explicit. If the threshold is set lower, the system becomes more sensitive, so it catches more real faults, but it also raises more false alarms on healthy machines. If the threshold is set higher, the system becomes calmer, so false alarms fall, but more real faults slip through quietly. There is no universally correct point, because the right balance depends on the cost of a missed fault compared with the cost of sending a technician to inspect a healthy machine. Setting the threshold from validation normal data is the honest way to choose it, because the choice is made before looking at the test answers, so the test results are not secretly tuned.

## Part 9: The Metrics, Explained One by One

The test set has 160 clips, and the confusion matrix summarises every decision. The model correctly accepted 74 of the 80 normal clips, and it wrongly raised an alarm on 6 normal clips. The model correctly caught 67 of the 80 anomalous clips, and it missed 13 anomalous clips. These four numbers, which are 74, 6, 67, and 13, are the raw material from which every headline metric is calculated.

Accuracy is the fraction of all decisions that were correct. The model made 141 correct decisions out of 160 total decisions, which gives an accuracy of 88.1 percent. Accuracy is easy to understand, but it can hide important detail, because it mixes the two kinds of mistakes into one number.

Precision answers the question of trust in an alarm. When the model raised an alarm, how often was it right? The model raised 73 alarms in total, because 67 true alarms plus 6 false alarms equals 73, and 67 of those alarms were correct, which gives a precision of 91.8 percent. High precision means that when the system cries wolf, there usually really is a wolf, so operators keep trusting the alarm.

Recall answers the question of coverage of faults. Of all the real faults, how many did the model catch? The model caught 67 of the 80 anomalous clips, which gives a recall of 83.8 percent. Recall is the metric that a maintenance manager feels most directly, because every missed fault is a machine that may go on to break.

The F1 score is a single number that balances precision and recall together. It is the harmonic mean of the two, which punishes a system that is excellent on one and terrible on the other. The F1 score here is 0.876, which says that precision and recall are both strong and reasonably balanced at the chosen threshold.

ROC AUC measures ranking quality across all possible thresholds rather than at one chosen threshold. In plain terms, it can be read as the probability that a randomly chosen anomalous clip receives a higher anomaly score than a randomly chosen normal clip. The ROC AUC here is 0.946, which means that if you pick one faulty clip and one normal clip at random, there is about a ninety four point six percent chance that the model scores the faulty clip as more anomalous. A useless model would score 0.5, which is the same as guessing, and a perfect model would score 1.0. Reporting ROC AUC alongside the threshold based metrics is good practice, because it separates the question of whether the scores rank clips well from the question of where the alarm line was drawn.

The false alarm rate on healthy clips is 7.5 percent, because 6 of the 80 normal test clips crossed the threshold. This is close to the roughly five percent rate that the threshold rule was designed to produce, and the small difference is expected because the test normal clips are different clips from the validation normal clips.

## Part 10: Results Per Fault Type

The per fault results show that the model does not treat all faults equally, and this breakdown is more informative than the single overall recall number.

Cavitation was caught in all 21 of its 21 test clips, which is a recall of 100 percent. This makes sense because cavitation adds bursts of broadband noise, and broadband noise changes spectral flatness, spectral entropy, band energy ratios, and crest factor all at once, so the feature vector moves far away from the normal region.

Looseness was caught in all 23 of its 23 test clips, which is also a recall of 100 percent. This also makes sense because irregular clicks create spikes, and spikes raise crest factor and raise the standard deviation of several frame level features, so the clip looks very different from a steady normal hum.

Bearing whine was caught in 15 of its 19 test clips, which is a recall of 78.9 percent. The whine adds high frequency energy, which should raise the spectral centroid and the high band energy ratio. The missed cases are most likely the subtle ones, where the randomised fault strength was low and the whine was too quiet to move the averaged features far enough.

Imbalance was caught in only 8 of its 17 test clips, which is a recall of 47.1 percent. This is the clear weak spot of the current system, and it is analysed in the next section.

## Part 11: Why Imbalance Fails, the Failure Analysis

The imbalance fault is a strong thump that repeats once per revolution, which means it repeats at the shaft frequency. The problem is that the normal machine already has strong energy at the shaft frequency and at its harmonics, because that harmonic stack is exactly how the normal sound was built. So the imbalance thump adds energy in a place where energy already exists, instead of adding energy in a new place like the bearing whine does.

There is a second problem, which is about timing. The special character of imbalance is not only where its energy sits in frequency, but also how its energy is arranged in time, because the thump arrives in a regular rhythm locked to the rotation. The current features mostly summarise each clip by the mean and standard deviation of frame level values, and that summarisation throws away much of the fine timing structure. Averaging is exactly the wrong operation for a fault whose signature is a repeating pulse pattern, because averaging smooths the pulses into the background hum.

The fix is therefore clear, and naming the fix is part of good failure analysis. The next version should add periodicity aware features, which are features that measure repeating rhythm. One example is envelope autocorrelation at the shaft rate. The envelope of a signal describes how its loudness rises and falls over time, and autocorrelation measures how similar the signal is to a delayed copy of itself. If the envelope repeats strongly at the delay that matches one shaft revolution, that is direct evidence of a once per revolution thump. Phase aware features and order tracking, which means analysing the signal relative to shaft rotation rather than relative to clock time, are related options in the same direction.

This failure is reported openly in the README rather than hidden. That honesty is a strength, because it shows that the results were examined rather than merely produced, and it gives the project a concrete and scientifically motivated next step.

## Part 12: The Stack and Why Each Piece Was Chosen

The project is written in Python because Python is the standard language for machine learning work, and because the needed scientific libraries are mature and freely available.

NumPy is used for fast numerical array work, because audio signals and spectra are naturally arrays of numbers, and NumPy operations on arrays are far faster and cleaner than hand written loops in pure Python.

SciPy is used for signal processing support, because it provides well tested building blocks for working with signals and transforms, which reduces the risk of subtle numerical mistakes.

scikit learn provides the IsolationForest model. Using a battle tested implementation for the model is the right choice, because the project contribution is the problem framing, the feature design, and the evaluation, not a reimplementation of a known algorithm. This is the opposite choice from the MFCC code, and the contrast is deliberate. The MFCCs were written from scratch because understanding the audio front end is central to this project, while the forest was taken from the library because reimplementing it would add risk without adding insight.

Streamlit provides the app interface. Streamlit lets a Python program become an interactive web page with very little frontend code, so the effort goes into the machine learning rather than into web development. The app has three tabs. The Detect tab lets you generate a sample clip or upload a WAV file and then shows the anomaly score and the verdict. The Blind listening test tab runs the ten clip guessing game and compares your score with the model score. The Metrics tab shows the measured results.

pytest runs the test suite, and all 9 tests pass. The tests check things such as determinism, which means that the same seed produces the same clip every time, the loudness protection, which means that loudness alone cannot separate the classes, the MFCC output shape, the feature vector dimension of 83, the detector behaviour, and the blind quiz scoring. Tests matter because they turn claims in the README into checked facts.

Librosa was deliberately not used. Librosa is a popular audio library that would have provided MFCCs in one line, but using it would have hidden the exact part of the pipeline that this project is meant to demonstrate understanding of.

## Part 13: Honest Limitations

The biggest limitation is that the data is synthetic. The sounds were generated in code from a simplified model of a machine, so the reported metrics describe performance on this synthetic benchmark only. They say nothing direct about performance on real machines, real microphones, real factory background noise, or real operating conditions that change with load and temperature. Anyone who quoted the 0.946 ROC AUC as expected real world performance would be misleading the listener, and this document deliberately does not do that.

The natural real data next step is a public dataset of real machine sounds, such as the MIMII dataset, which contains recordings of industrial machines with normal and anomalous examples. A stronger version would train on real recordings, test across different machines of the same type, and test across different operating conditions, because a model that only works on the exact machine it trained on has limited value.

There are smaller limitations as well. Only one machine type and one speed range are modelled, with the shaft frequency between 45 Hz and 75 Hz. Each clip is only one and a half seconds long at a 16 kHz sample rate, so very slow developing patterns cannot be seen. The system answers only the normal versus abnormal question, and it makes no attempt to classify which fault occurred. Fault strengths are randomised, so some test faults are subtle by design, and the misses are real misses rather than cases that were removed to make the score look better.

## Part 14: What Version Two Would Add

Version two would start with real data, because real recordings are the only way to learn how the method behaves under factory noise and microphone variation. It would add periodicity aware features such as envelope autocorrelation at the shaft rate, because the failure analysis identified exactly that gap for the imbalance fault. It would compare IsolationForest with an autoencoder approach, where a neural network learns to reconstruct normal sound and reconstruction error becomes the anomaly score, because comparing two principled methods is stronger science than reporting one method alone. It would also attempt fault type classification as a second stage after detection, because telling a technician which fault is likely is more actionable than only saying that something sounds wrong. Each of these steps follows directly from a measured weakness or a stated limitation, which is how a project grows in a disciplined way.

## Part 15: The Interview Line and Interview Questions With Answers

The one line interview summary is this. I built an unsupervised audio anomaly detector that learns normal machine sound from synthetic clips, extracts MFCC and spectral features that I implemented from scratch, scores new clips with an IsolationForest trained only on normal data, reaches a ROC AUC of 0.946 on a held out test set, and I analysed why the imbalance fault is the weak case.

Question one: Why did you train only on normal data? The answer is that real fault data is scarce and expensive, while normal data is plentiful, so learning normal behaviour and flagging deviations matches the real constraint of predictive maintenance. Training a supervised classifier on synthetic faults would have produced a prettier number while ignoring that constraint.

Question two: Why IsolationForest and not a neural network? The answer is that the input is an 83 dimensional feature vector, the dataset is small, and IsolationForest is unsupervised, fast, and explainable through the idea that anomalies are easy to isolate. A neural autoencoder is a planned comparison for version two, when real data makes the extra complexity worthwhile.

Question three: How did you stop the model from cheating? The answer is that every clip is RMS normalised to a randomised level, so loudness does not separate the classes, and a test asserts this property. The train, validation, and test clips also use different random seeds, and the threshold is set from validation data rather than tuned on the test answers.

Question four: How did you choose the threshold? The answer is that the threshold is the 95th percentile of validation normal anomaly scores, which targets roughly a five percent false alarm rate on healthy machines. The tradeoff is explicit, because lowering the threshold catches more faults but creates more false alarms, and the right point depends on the relative cost of each mistake.

Question five: Which metric matters most? The answer is that it depends on the deployment cost structure. Recall matters when a missed fault is very expensive, precision matters when false alarms waste technician time and destroy trust, and ROC AUC is useful for comparing scoring quality independent of one threshold choice. Reporting all of them is more honest than reporting accuracy alone.

Question six: What failed and what did you learn? The answer is that imbalance recall was only 47.1 percent, because the once per revolution thump adds energy at the shaft frequency where normal harmonics already live, and because mean and standard deviation summarisation discards the repeating timing pattern. The fix is periodicity aware features such as envelope autocorrelation at the shaft rate.

Question seven: Would this work on a real factory machine? The honest answer is that the current numbers are from synthetic data, so they prove the pipeline and the method rather than real world performance. The next step is training and validating on real recordings such as the MIMII dataset, across machines and operating conditions, before any real performance claim is made.

Question eight: What do the MFCCs actually capture? The answer is that they capture the shape of the spectrum on a hearing based frequency scale, compressed into 13 coefficients, with delta features capturing how that shape changes over time. They were implemented from scratch with a mel filterbank, a logarithm, and a discrete cosine transform, rather than taken from librosa.

## Part 16: How to Run It

To run the project, you create a Python virtual environment, install the requirements, run the training script to generate the data and train and evaluate the model, run the pytest suite to check the 9 tests, and start the Streamlit app to use the Detect tab, the Blind listening test tab, and the Metrics tab. The training script writes the generated WAV files and metadata, the saved detector model, and the metrics and predictions reports, so every number in this document can be traced back to a file that the code produced.
