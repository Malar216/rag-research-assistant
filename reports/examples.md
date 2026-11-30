# Worked examples: BM25 misses, the full system finds

Test research queries whose source paper BM25 does not rank in its top 10, while the deployed system (fine-tuned MiniLM + BM25 hybrid) ranks it first. Each shows the final cited summary from `rpa query`.

## “A method for quickly learning new task categories by leveraging pre-defined concept definitions instead of requiring full cross-domain alignment during training”

*Style: concept paraphrase. Source paper: **Zero-Shot Adaptive Transfer for Conversational Language Understanding** (1808.10059).*

**BM25's top 3 papers** (the source paper is not in its top 10): *Short-Text Classification Using Unsupervised Keyword Expansion*; *Exploring Domain Shift in Extractive Text Summarization*; *Transductive Learning with String Kernels for Cross-Domain Text Classification*

**Full system**: the source paper ranks first; it is cited in the summary.

> The paper "Zero-Shot Adaptive Transfer for Conversational Language Understanding" proposes a method that formulates slot tagging as detecting spans containing values for each slot, utilizing a shared latent semantic space to enable domain adaptation through fine-tuning without requiring explicit concept alignments [1808.10059:c0002]. This approach contrasts with traditional methods that require explicit concept alignments, which are described as a non-trivial task that can miss reusable concepts and hinder generalization to unseen slots [1808.10059:c0002]. By embedding slot descriptions in a shared latent space, the method allows for quick learning of new task categories using only a handful of target domain data [1808.10059:c0002]. While other papers discuss domain adaptation through vector space alignment or cross-lingual pre-training, the specific strategy of leveraging pre-defined concept definitions to avoid full cross-domain alignment is detailed in the zero-shot learning approach for slot tagging [1808.10059:c0002]. The study highlights that this zero-shot model architecture differs from prior semi-supervised settings by adding an attention layer to produce specific outputs [1808.10059:c0002]. This technique effectively addresses the drawback of requiring explicit concept alignments found in previous domain adaptation techniques [1808.10059:c0002].

1. *Zero-Shot Adaptive Transfer for Conversational Language Understanding*, Introduction `[1808.10059:c0002]`

*19.1 s end to end; 0 sentence(s) dropped by the citation check.*

## “reinforcement learning semantic text manipulation robustness testing”

*Style: keyword query. Source paper: **Generating Black-Box Adversarial Examples for Text Classifiers Using a Deep Reinforced Model** (1909.07873).*

**BM25's top 3 papers** (the source paper is not in its top 10): *Learning Data Manipulation for Augmentation and Weighting*; *Learning to Select Bi-Aspect Information for Document-Scale Text Content Manipulation*; *Trading the Twitter Sentiment with Reinforcement Learning*

**Full system**: the source paper ranks first; it is cited in the summary.

> One approach uses a deep reinforced model to generate black-box adversarial examples for text classifiers, finding that these perturbations can be semantics-preserving while successfully fooling models on tasks like sentiment classification [1909.07873:c0000]. Another study proposes a reinforcement learning technique to predict stock price direction using Twitter sentiment, noting that Q-learning performance varies due to the random nature of exploration and exploitation [1801.02243:c0015]. A third method formulates data manipulation as a reward function within a reinforcement learning framework to learn text transformation networks for augmentation, distinct from treating augmentation as a policy [1910.12795:c0000][1910.12795:c0004]. While some works focus on generating adversarial examples to test model vulnerabilities, others utilize reinforcement learning to improve model training through data weighting and augmentation [1910.12795:c0000]. Additionally, research on verified robustness employs interval bound propagation to check if models preserve predictions against symbol substitutions, offering a different verification strategy compared to reinforcement learning-based generation [1909.01492:c0019][1909.01492:c0021]. Finally, unsupervised text content manipulation is also explored using competing learning objectives to achieve style preservation and content fidelity, though this specific work does not explicitly mention reinforcement learning [1901.09501:c0023].

1. *Generating Black-Box Adversarial Examples for Text Classifiers Using a Deep Reinforced Model*, Abstract `[1909.07873:c0000]`
2. *Trading the Twitter Sentiment with Reinforcement Learning*, Results `[1801.02243:c0015]`
3. *Learning Data Manipulation for Augmentation and Weighting*, Abstract `[1910.12795:c0000]`
4. *Learning Data Manipulation for Augmentation and Weighting*, Related Work `[1910.12795:c0004]`
5. *Achieving Verified Robustness to Symbol Substitutions via Interval Bound Propagation*, Method `[1909.01492:c0019]`
6. *Achieving Verified Robustness to Symbol Substitutions via Interval Bound Propagation*, Experiments `[1909.01492:c0021]`
7. *Toward Unsupervised Text Content Manipulation*, Other `[1901.09501:c0023]`

*20.9 s end to end; 1 sentence(s) dropped by the citation check.*

## “How can automatically refining poorly constructed questions in online forums improve their clarity and accuracy?”

*Style: natural question. Source paper: **How to Ask Better Questions? A Large-Scale Multi-Domain Dataset for Rewriting Ill-Formed Questions** (1911.09247).*

**BM25's top 3 papers** (the source paper is not in its top 10): *Identifying Products in Online Cybercrime Marketplaces: A Dataset for Fine-grained Domain Adaptation*; *Smarnet: Teaching Machines to Read and Comprehend Like Human*; *How we do things with words: Analyzing text as social and cultural data*

**Full system**: the source paper ranks first; it is cited in the summary.

> Automatically refining poorly constructed questions can improve clarity by reinserting dropped function words and correcting syntax, as demonstrated by the Base-NMT system in [1705.07830:c0030]. However, combining neural models trained on question rewriting and grammar error correction datasets achieves the best results in automatic metrics but still suffers from semantic drift that generates non-existent words [1911.09247:c0026]. To address these limitations, researchers propose modeling the process whereby question content changes, noting that such rewrites often require extra context information like question descriptions [1911.09247:c0026]. Another approach involves using reinforcement learning to actively reformulate questions, where an agent learns to send reformulated questions to a backend QA system to maximize the chance of getting the correct answer [1705.07830:c0001]. This active strategy allows users to overcome uncertainty by issuing multiple searches and aggregating responses, similar to how humans reformulate questions in the face of complex information needs [1705.07830:c0001]. Additionally, unsupervised question decomposition can map hard questions to simpler ones by retrieving relevant sub-question candidates from a large corpus of simple questions [2002.09758:c0002]. While some methods focus on structural improvements, others emphasize the need for context-sensitive rewriting to avoid introducing or deleting new information incorrectly [1911.09247:c0009].

1. *Ask the Right Questions: Active Question Reformulation with Reinforcement Learning*, Other `[1705.07830:c0030]`
2. *How to Ask Better Questions? A Large-Scale Multi-Domain Dataset for Rewriting Ill-Formed Questions*, Method `[1911.09247:c0026]`
3. *Ask the Right Questions: Active Question Reformulation with Reinforcement Learning*, Abstract `[1705.07830:c0001]`
4. *Unsupervised Question Decomposition for Question Answering*, Introduction `[2002.09758:c0002]`
5. *How to Ask Better Questions? A Large-Scale Multi-Domain Dataset for Rewriting Ill-Formed Questions*, Experiments `[1911.09247:c0009]`

*22.2 s end to end; 1 sentence(s) dropped by the citation check.*
