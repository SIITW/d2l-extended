<a id="chap_mdl-probability-statistics"></a>

# Probability and Statistical Learning

Throughout the main text, we train regression models with squared error and
classifiers with cross-entropy ([sec_linear_regression](../chapter_linear-regression/linear-regression.md#sec_linear_regression),
[sec_softmax](../chapter_linear-classification/softmax-regression.md#sec_softmax)), report accuracies on finite test sets, and pick models
by comparing validation scores ([sec_generalization_basics](../chapter_linear-regression/generalization.md#sec_generalization_basics)). Every
one of those steps draws an inference from a finite sample. Consider a coin
that lands heads $9$ times in $13$ flips: its empirical bias is
$9/13 \approx 0.69$, yet a fair coin produces at least nine heads more than
one time in eight. A test accuracy is that same coin flipped once per test
example, and this chapter develops the mathematics that explains when finite
samples support reliable conclusions and when they mislead us.

Sorting out sample uncertainty rests on four distinct ideas: a *distribution*
describing how outcomes vary; an *estimator* mapping a sample to a number,
whose spread across hypothetical samples differs from a *posterior*
conditioned on the single sample in front of us; and a *generalization bound*
certifying when low error on a finite sample guarantees low error on fresh
data.

We take these four ideas in order. First, we establish continuous densities
([sec_mdl-random_variables](mdl-random-variables.md#sec_mdl-random_variables)), joint distributions and Jacobian
transformations ([sec_mdl-joint-distributions](mdl-joint-distributions.md#sec_mdl-joint-distributions)), the standard named
distributions ([sec_mdl-distributions](mdl-distributions.md#sec_mdl-distributions)), and their unification in the
exponential family ([sec_mdl-exponential-family](mdl-exponential-family.md#sec_mdl-exponential-family)), which explains why
linear, logistic, and softmax regression all share the gradient "prediction
minus observation." Next, [sec_mdl-statistics](mdl-statistics.md#sec_mdl-statistics) develops error bars,
hypothesis tests, confidence intervals, and the bootstrap, while
[sec_mdl-maximum_likelihood](mdl-maximum-likelihood.md#sec_mdl-maximum_likelihood) derives our training losses from maximum
likelihood and links parameter variance to Fisher curvature. Hidden variables
motivate the evidence lower bound and expectation--maximization
([sec_mdl-latent-em-elbo](mdl-latent-em-elbo.md#sec_mdl-latent-em-elbo)), followed by Laplace, Monte Carlo, Markov
chain Monte Carlo, and variational approximations when posteriors lack closed
forms ([sec_mdl-bayesian-computation](mdl-bayesian-computation.md#sec_mdl-bayesian-computation)). Finally,
[sec_mdl-concentration-generalization](mdl-concentration-generalization.md#sec_mdl-concentration-generalization) proves finite-sample tail
bounds and high-dimensional shell concentration,
[sec_mdl-generalization-bounds](mdl-generalization-bounds.md#sec_mdl-generalization-bounds) extends them to post-selection uniform
convergence ([chap_classification_generalization](../chapter_linear-classification/generalization-classification.md#chap_classification_generalization)), and
[sec_mdl-naive_bayes](mdl-naive-bayes.md#sec_mdl-naive_bayes) puts distributions, smoothing, and calibration to
work on image classification.

Readers familiar with [sec_prob](../chapter_preliminaries/probability.md#sec_prob) can skim the opening moment algebra,
and [sec_mdl-bayesian-computation](mdl-bayesian-computation.md#sec_mdl-bayesian-computation) and [sec_mdl-naive_bayes](mdl-naive-bayes.md#sec_mdl-naive_bayes)
can be skipped on a first pass without breaking later dependencies. Full
entropy and divergence theory continues in
[chap_mdl-information-theory](../chapter_mdl-information-theory/index.md#chap_mdl-information-theory), while measure theory, time series, and
nonparametric extensions are surveyed in
[sec_mdl-probability-statistics-further-reading](further-reading.md#sec_mdl-probability-statistics-further-reading).
