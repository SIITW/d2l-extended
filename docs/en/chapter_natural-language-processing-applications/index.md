<a id="chap_nlp_app"></a>

# Natural Language Processing: Applications

We have seen how to represent tokens in text sequences and train their representations in [chap_nlp_pretrain](../chapter_natural-language-processing-pretraining/index.md#chap_nlp_pretrain).
Such pretrained text representations can be fed to various models for different downstream natural language processing tasks.

In fact,
earlier chapters have already discussed some natural language processing applications
*without pretraining*,
just for explaining deep learning architectures.
For instance, in [chap_rnn](../chapter_recurrent-neural-networks/index.md#chap_rnn),
we have relied on RNNs to design language models to generate novella-like text.
In [chap_transformers](../chapter_transformers/index.md#chap_transformers) and [chap_modern_rnn](../chapter_recurrent-modern/index.md#chap_modern_rnn),
we have also designed encoder--decoder models, transformer-based and
recurrent, for sequence-to-sequence tasks such as machine translation.

However, this book does not intend to cover all such applications in a comprehensive manner.
Instead,
our focus is on *how to apply (deep) representation learning of languages to addressing natural language processing problems*.
Given pretrained text representations,
this chapter will explore two 
popular and representative
downstream natural language processing tasks:
sentiment analysis and natural language inference,
which analyze single text and relationships of text pairs, respectively.

<a id="fig_nlp-map-app"></a>

![Pretrained text representations can be fed to various deep learning architectures for different downstream natural language processing applications. This chapter focuses on how to design models for different downstream natural language processing applications.](../../../assets/en/img/nlp-map-app.svg)

**Figure.** Pretrained text representations can be fed to various deep learning architectures for different downstream natural language processing applications. This chapter focuses on how to design models for different downstream natural language processing applications.

As depicted in [Figure](#fig_nlp-map-app),
this chapter focuses on describing the basic ideas of designing natural language processing models using different types of deep learning architectures, such as MLPs, CNNs, RNNs, and attention.
Though it is possible to combine any pretrained text representations with any architecture for either application in [Figure](#fig_nlp-map-app),
we select a few representative combinations.
Specifically, we will explore popular architectures based on RNNs and CNNs for sentiment analysis.
For natural language inference, we choose attention and MLPs to demonstrate how to analyze text pairs.
In the end, we introduce how to fine-tune a pretrained BERT model
for a wide range of natural language processing applications,
such as on a sequence level (single text classification and text pair classification)
and a token level (text tagging and question answering).
As a concrete empirical case,
we will fine-tune BERT for natural language inference.

As we have introduced in [sec_bert](../chapter_natural-language-processing-pretraining/bert.md#sec_bert),
BERT requires minimal architecture changes
for a wide range of natural language processing applications.
However, this benefit comes at the cost of fine-tuning
a huge number of BERT parameters for the downstream applications.
When space or time is limited,
those crafted models based on MLPs, CNNs, RNNs, and attention
are more feasible.
In the following, we start with the sentiment analysis application
and illustrate the model design based on RNNs and CNNs, respectively.
