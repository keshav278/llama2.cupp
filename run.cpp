#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#if defined _WIN32
    #include "win.h"
    #include <io.h>
#else
    #include <unistd.h>
    #include <sys/mman.h>
#endif
#include <vector>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iostream>
#include <chrono>

struct Config {
    // number of features for each token embedding
    int dim;
    // inner dimension for feed-forward network
    // which is like an mlp
    int hidden_dim;
    // number of transformer blocks
    int n_layers;
    // number of attention blocks/"heads"
    // per transformer block
    int n_heads;
    // number of key/value blocks/"heads"
    // usually one per attention head
    // but multiquery so multiple queries share one kv head
    int n_kv_heads;
    // number of unique tokens that can be put out
    int vocab_size;
    // max sequence length
    int seq_len; 
};

//non-owning pointers into the mapped transformer weights
struct TransformerWeights {
    // token ID -> embedding vector contiguous mapping
    // (vocab_size,dim)
    float* token_embedding_table;
    // weights for rmsnorms
    float* rms_att_weight; // (layer, dim) rmsnorm before attention, per layer
    float* rms_ffn_weight; // (layer, dim) rmsnorm before ffn, per layer
    // weights for matmuls
    // head_dim = dim / n_heads
    float* wq; // (layer, dim, dim) embedding => query projection for all heads combined
    float* wk; // (layer, dim or n_kv_heads*head_dim, dim) embedding => key projection for all heads combined
    float* wv; // (layer, dim or n_kv_heads*head_dim, dim) embedding => value projection for all heads combined
    float* wo; // (layer, dim, dim) attention result projection from all heads concatenated => embedding sized output 
    // weights for ffn
    float* w1; // (layer, hidden_dim, dim) the "gated" projection
    float* w2; // (layer, dim, hidden_dim) the "down" projection
    float* w3; // (layer, hidden_dim, dim) the "up" projection
    // final rmsnorm
    float* rms_final_weight; // (dim,)
    // freq_cis(cosine and sine) for RoPE relatively positional embeddings (rotational)
    float* freq_cis_real; // (seq_len, dim/2)
    float* freq_cis_imag; // (seq_len, dim/2)
    // (optional) classifier weights for the logits, on the last layer
    float* wcls; //(vocab_size, dim);
};

struct RunContext {

    std::vector<float> x; // current token's main representation (dim,)
    std::vector<float> xb; // current token's residual branch which goes through attn (dim,)
    std::vector<float> xb2; // an additional buffer just for convenience (dim,)

    std::vector<float> hb; // buffer for hidden dimension in the ffn (hidden_dim,) gated branch
    std::vector<float> hb2; // buffer for hidden dimension in the ffn (hidden_dim,) other branch

    // Q,K,V for the current layer's attention block, key and value being (dim,) and not (n_kv_heads * head_dim,)
    // indicates standard MHA
    std::vector<float> q; // query (dim,)
    std::vector<float> k; // key (dim,)
    std::vector<float> v; // value (dim,)

    std::vector<float> att; // buffer for scores/attention values (n_heads, seq_len)
    std::vector<float> logits; // output logits (vocab_size,)
    // kv cache
    std::vector<float> key_cache;   // (layer, seq_len, dim)
    std::vector<float> value_cache; // (layer, seq_len, dim)
};

void allocateRunContext(RunContext* ctx, Config* cfg) {

    ctx->x.resize(cfg->dim);
    ctx->xb.resize(cfg->dim);
    ctx->xb2.resize(cfg->dim);

    ctx->hb.resize(cfg->hidden_dim);
    ctx->hb2.resize(cfg->hidden_dim);

    ctx->q.resize(cfg->dim);
    ctx->k.resize(cfg->dim);
    ctx->v.resize(cfg->dim);

    ctx->att.resize(cfg->n_heads * cfg->seq_len);
    ctx->logits.resize(cfg->vocab_size);

    ctx->key_cache.resize(cfg->n_layers * cfg->seq_len * cfg->dim);
    ctx->value_cache.resize(cfg->n_layers * cfg->seq_len * cfg->dim);
}

struct WeightReader {
    float* ptr;

    float* take(size_t count) {
        float* start = ptr;
        ptr+=count;
        return start;
    }
};

//not allocating any memory or copying, creating pointers to the offsets in weights_ptr
/*
f / ptr
│
├─ token_embedding_table: vocab_size × dim floats
├─ rms_att_weight:       n_layers × dim floats
├─ wq:                   n_layers × dim × dim floats
├─ wk:                   n_layers × dim × dim floats
├─ wv:                   n_layers × dim × dim floats
├─ wo:                   n_layers × dim × dim floats
├─ rms_ffn_weight:       n_layers × dim floats
├─ w1:                   n_layers × dim × hidden_dim floats
├─ w2:                   n_layers × hidden_dim × dim floats
├─ w3:                   n_layers × dim × hidden_dim floats
├─ rms_final_weight:     dim floats
├─ freq_cis_real:        seq_len × (head_size / 2) floats
├─ freq_cis_imag:        seq_len × (head_size / 2) floats
└─ wcls:                 either shared embedding weights or remaining floats
*/
void initializeCheckpointWeights(TransformerWeights* weights, Config* config, float* weights_ptr, int shared_weights) {
    WeightReader wr{weights_ptr};

    weights->token_embedding_table = wr.take(config->vocab_size * config->dim);
    weights->rms_att_weight = wr.take(config->n_layers * config->dim);

    weights->wq = wr.take(config->n_layers * config->dim * config->dim);
    weights->wk = wr.take(config->n_layers * config->dim * config->dim);
    weights->wv = wr.take(config->n_layers * config->dim * config->dim);
    weights->wo = wr.take(config->n_layers * config->dim * config->dim);

    weights->rms_ffn_weight = wr.take(config->n_layers * config->dim);

    weights->w1 = wr.take(config->n_layers * config->dim * config->hidden_dim);
    weights->w2 = wr.take(config->n_layers * config->dim * config->hidden_dim);
    weights->w3 = wr.take(config->n_layers * config->dim * config->hidden_dim);

    weights->rms_final_weight = wr.take(config->dim);

    int head_size = config->dim / config->n_heads;
    weights->freq_cis_real = wr.take(config->seq_len * (head_size) / 2);
    weights->freq_cis_imag = wr.take(config->seq_len * (head_size) / 2);
    
    weights->wcls = shared_weights ? weights->token_embedding_table : wr.take(config->vocab_size * config->dim);
    return;

}

void bpe_encode(char* prompt, std::vector<std::string>& vocab, std::vector<float>& vocab_scores,
                int vocab_size, unsigned int max_token_length, std::vector<int>& prompt_tokens) {
    // if each word was a token, we would search the vocab for the word, and push the corresponding id into prompt_tokens
    // but this is byte pair encode, so we break down the prompt into bytes, then greedily merge according to the vocab_scores
    // when we can't merge anymore, we check the tokens and push the corresponding ids into prompt_tokens
    
    //split the prompt into byte tokens first
    std::string prmpt(prompt);
    std::vector<std::string> tokens;
    for(auto& ch : prmpt) {
        std::string byte{ch};
        tokens.push_back(byte);
    }

    for(auto& token : tokens) {
        auto it = std::find(vocab.begin(), vocab.end(), token);
    }
    do
    {
        // naive way
        // for each pair, check if present in vocab
        // if yes, check corresponding score
        // keep track of highest score, and the position of this score occurring
        // merge the highest priority
        // repeat
        // break if no further merges are possible
        // scores are negative
        float max_score = -40000.0f;
        int max_score_pos = -1;
        for(int i = 0; i < tokens.size() - 1; i++) {
            std::string pair = tokens[i] + tokens[i+1];
            // this is expensive, replace with a hashmap lookup
            auto it = std::find(vocab.begin(), vocab.end(), pair);
            if(it == vocab.end())
                continue;
            auto index = it - vocab.begin();
            if(vocab_scores[index] > max_score){
                max_score = vocab_scores[index];
                max_score_pos = i;
            }
        }
        if(max_score_pos == -1){
            break;
        }
        tokens[max_score_pos] = tokens[max_score_pos] + tokens[max_score_pos+1];
        tokens.erase(tokens.begin() + max_score_pos + 1);
    } while (1);
    //tokens vector should have the final strings. get corresponding ids in prompt_tokens
    for(auto& token : tokens) {
        auto it = std::find(vocab.begin(), vocab.end(), token);
        prompt_tokens.push_back(it - vocab.begin());
    }
    return;
}

void rmsnorm(std::vector<float>& xb, std::vector<float>& x, float* rms_attn_l) {

    // calculate root mean square 
    // RMS(x) = sqrt((x_1^2 + x_2^2 ... + x_dim^2) / n) 
    float rms = 0.0f;
    for(auto a : x){
        rms += a*a;
    }
    auto dim = x.size();
    // rms = sqrt(rms / (1.0f * dim));

    // // normalize x with RMS, scale with per-dim rms weight gamma
    // // RMSNorm(x_i) = gamma_i * x_i / RMS(x)
    // for(int i = 0; i < dim; i++) {
    //     xb[i] = *(rms_attn_l + i) * x[i];
    //     xb[i] /= rms;
    // }

    // corrections to above logic
    // repeated division -> bad
    // if RMS = 0, /=rms  will be undefined, add epsilon

    rms /= dim;
    rms += 1e-5f;
    auto inv_rms = 1.0f / std::sqrt(rms);

    for(int i = 0; i < dim; i++) {
        xb[i] = *(rms_attn_l + i) * x[i] * inv_rms;
    }
    return;
}

// not a general matmul, one of the matrices is a vector, other is weight matrix
// out (dim_out x 1) = W(dim_out x dim_in) @ in(dim_in x 1)
void matmul(std::vector<float>& out, std::vector<float>& in, float* w, int dim_in, int dim_out) {
    
    // each row is computed independently, so can be parallelized
    int i;
    #pragma omp parallel for private(i)
    for(i = 0; i < dim_out; i++) {
        float dot_prod = 0.0f;
        //for(int j = 0; j < 1; j++) {
            for(int k = 0; k < dim_in; k++) {
                dot_prod += *(w + /*j*/i*dim_in + k) * in[k];
            }
        //}
        out[i] = dot_prod;
    }
}

void softmax(std::vector<float>& x, int start_idx, int len) {
    // softmax(X) = {e^(x_i) / sum(e^(x_i)) , x_i E X}
    // subtract max value before exp for stability, does not change output
    float exp_sum = 0.0f;
    float max_val = *std::max_element(x.begin() + start_idx, x.begin() + start_idx + len);
    for(int i = 0; i < len; i++) {
        float e = expf(x[start_idx + i] - max_val);
        exp_sum += e;
        x[start_idx + i] = e; 
    }
    auto exp_sum_inv = 1.0f / exp_sum;
    for(int i = 0; i < len; i++) {
        x[start_idx + i] *= exp_sum_inv;
    }
    return;
}
// a = a + b for residual connections
void accum(std::vector<float>& a, std::vector<float>& b, int len) {
    for (int i = 0; i < len; i++) {
        a[i] += b[i];
    }
    return;
}

void transformer(int token, int pos, Config* config, RunContext* ctx, TransformerWeights* weights) {

    // token to vector embedding, store in x
    // assuming row major
    int dim = config->dim;
    auto embed = weights->token_embedding_table;
    // ctx->x = std::vector<float>(embed + token * dim,
    //      embed + token * config->dim + dim);
    std::copy_n(embed + token * dim, dim, ctx->x.begin());

    int head_size = dim / config->n_heads;

    // rotary positional embeddings values for pos
    // rotation looks like cos(theta) +- i.sin(theta), real stores cosine terms, imag stores sine terms
    // RoPE discussed further below
    auto freq_cis_real_row = weights->freq_cis_real + pos * head_size / 2;
    auto freq_cis_imag_row = weights->freq_cis_imag + pos * head_size / 2;

    // forwarding loop for all layers
    // subsequent layer needs output x of previous layer
    for (int l = 0; l < config->n_layers; l++) {

        // attention rmsnorm
        rmsnorm(ctx->xb, ctx->x, weights->rms_att_weight + l * dim);

        // qkv matmuls to get the big Q, K, V matrices for each layer
        // Q_l = Wq_l @ xb where xb is (dim,), Wq_l is (dim,dim) for the current layer
        // so weights retrieved by l 
        // similar for K and V
        matmul(ctx->q, ctx->xb, weights->wq + l * dim * dim, dim, dim);
        matmul(ctx->k, ctx->xb, weights->wk + l * dim * dim, dim, dim);
        matmul(ctx->v, ctx->xb, weights->wv + l * dim * dim, dim, dim);

        // apply RoPE for Q and K vectors for each head, this is not computed per layer
        // so suppose query for pos m gets rotated by theta_m, key for pos n gets rotated by theta_n
        // attention later is computed from dot product of rotated query and key
        // Q(theta_m) . K(theta_n) simplifies to Q . (theta_m - theta_n) K
        // theta_m - theta_n = frequency . (m - n), where frequency_i = 10000^(-2(i-1)/head_size)
        // angle = pos × frequency_for_this_dimension_pair
        // freq_cis_real_row[pair] = cos(angle)
        // freq_cis_imag_row[pair] = sin(angle)
        // so freq_cis_real and freq_cis_imag scale based on position
        // and the relative position (m - n) is encoded in the attention dot product to learn patterns
        for (int h = 0; h < config->n_heads; h++) {
            // get q and k vector base for current head
            int qk_start = h * head_size;
            // rotate (q_i,q_i+1) and (k_i,k_i+1) by freq_cis_real and freq_cis_imag
            // i grows by 2, so the cos and sin terms need to be indexed with i/2 to grow by 1
            for (int i = 0; i < head_size; i+=2) {
                float q0 = ctx->q[qk_start + i];
                float q1 = ctx->q[qk_start + i + 1];
                float k0 = ctx->k[qk_start + i];
                float k1 = ctx->k[qk_start + i + 1];
                float freq_r = freq_cis_real_row[i/2];
                float freq_i = freq_cis_imag_row[i/2];
                ctx->q[qk_start + i] = q0 * freq_r - q1 * freq_i;
                ctx->q[qk_start + i + 1] = q0 * freq_i + q1 * freq_r;
                ctx->k[qk_start + i] = k0 * freq_r - k1 * freq_i;
                ctx->k[qk_start + i + 1] = k0 * freq_i + k1 * freq_r;
            }
        }

        // save key, value for this position to kv cache
        // key_cache[layer][position][dimension]
        // each position occupies dim floats
        int layer_offset = l * config->seq_len * dim;
        std::copy_n(ctx->k.begin(), dim, ctx->key_cache.begin() + layer_offset + pos * dim);
        std::copy_n(ctx->v.begin(), dim, ctx->value_cache.begin() + layer_offset + pos * dim);

        // multihead attention. attention for the heads are independently computed.
        // they represent parallel relationships at one level of representation
        // whereas the layers represent sequential transformations that compose those relationships
        int h;
        #pragma omp parallel for private(h)
        for(h = 0; h < config->n_heads; h++) {
            // self_attn[pos, h] = softmax(q[pos,h] @ k[0:pos, h]^T / sqrt(head_size)) @ v[0:pos,h]

            // we don't know future tokens, so an implicit causal mask is in place
            // this is self attention, because the query, key and value are obtained from the same sequence
            // that is why llama2 is decoder-only

            // get q[pos,h] start index
            int q_start_idx = h * head_size;
            // get attn_h index from which computed value is stored
            int attn_start_idx = h * config->seq_len;

            for (int t = 0; t <= pos; t++) {
                // get k[0:pos, h] start index
                int k_start_idx = layer_offset + q_start_idx;
                float score = 0.0f;
                // the matmul 0:pos looks like this
                /* [q(pos, 0) q(pos, 1) ... q(pos, head_size - 1)]      [k(0, 0) k(1, 0) ... k(pos, 0)]
                                                                        |k(0, 1) k(1, 1) ... k(pos, 1)|
                                                                x                       .    
                                                                                        .    
                                                                        [k(0, head_size - 1) k(1, head_size - 1) ... k(pos, head_size - 1)]    
                */
                // so each element of the score is just dot product of the row and col above
                // the key matrix shown here is transposed, so access is column major
                // so k(0,0) and k(0,1) are next to each other in memory
                for (int i = 0; i < head_size; i++) {
                    score += ctx->q[q_start_idx + i] * ctx->key_cache[k_start_idx + t * dim + i];
                }
                score /= sqrtf(head_size);
                //store in att
                ctx->att[attn_start_idx + t] = score;
            }

            // softmax the scaled dot product from [0,pos]
            softmax(ctx->att, attn_start_idx, pos + 1);

            // weighted sum of value cache from 0:pos
            // attn_weights (1 x pos + 1) @ value (pos + 1 x head_size) = output (1 x head_size)
            // store back into xb (head by head)
            // xb is temporary for this layer, so need to zero-out 
            // to avoid previous values corrupting it
            int xb_head_idx = h * head_size;
            std::fill(ctx->xb.begin() + xb_head_idx,
                      ctx->xb.begin() + xb_head_idx + head_size,0);
            
            for(int t = 0; t <= pos; t++) {
                //get the correct value cache start index
                int v_start_idx = layer_offset + h * head_size + t * dim;
                // get attention weight for this position
                float a = ctx->att[attn_start_idx + t];
                // accumulate weighted value into xb for positions so far
                for (int i = 0; i < head_size; i++) {
                    ctx->xb[xb_head_idx + i] += a * ctx->value_cache[v_start_idx + i];
                }
            }
            
            // final output projection 
            matmul(ctx->xb2, ctx->xb, weights->wo + l * dim * dim, dim, dim);

            // residual connection back into x
            accum(ctx->x, ctx->xb2, dim);

        }
    }
    return;
}

void main(int argc, char *argv[]) {

    char* checkpoint{nullptr};
    float temperature{0.9f}; // controls sampling randomness
    int steps{256}; //number of iterations for generating tokens
    char* prompt{nullptr};

    //read from args
    if (argc < 2) {
        printf("Usage: %s <checkpoint_file> [temperature] [steps] [prompt]\n", argv[0]);
        return;
    }
    if (argc >= 2){
        checkpoint = argv[1];
    }
    if (argc >= 3){
        temperature = atof(argv[2]);
    }
    if (argc >= 4){
        steps = atoi(argv[3]);
    }
    if (argc >= 5){
        prompt = argv[4];
    }
    
    //read in the pytorch model weights and bias

    Config config;
    TransformerWeights weights;
    float* data{nullptr};
    long file_size;
    int fd = 0;
    {
        FILE *file = fopen(checkpoint, "rb");
        if (!file) { printf("Couldn't open file %s\n", checkpoint); return; }
        // read in the config header
        if (fread(&config, sizeof(Config), 1, file) != 1) { return; }
        // negative vocab size is hacky way of signaling unshared weights. bit yikes.
        int shared_weights = config.vocab_size > 0 ? 1 : 0;
        config.vocab_size = abs(config.vocab_size);
        // figure out the file size
        fseek(file, 0, SEEK_END); // move file pointer to end of file
        file_size = ftell(file); // get the file size, in bytes
        fclose(file);
        // memory map the Transformer weights into the data pointer
        fd = _open(checkpoint, O_RDONLY); // open in read only mode
        if (fd == -1) { printf("open failed!\n"); return; }
        data = static_cast<float*>(mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0));
        if (data == MAP_FAILED) { printf("mmap failed!\n"); return; }
        float* weights_ptr = data + sizeof(Config)/sizeof(float);
        initializeCheckpointWeights(&weights, &config, weights_ptr, shared_weights);
    }
    
    if (steps <= 0 || steps > config.seq_len) { steps = config.seq_len; }
    
    //load tokenizer.bin
    std::vector<std::string> vocab;
    std::vector<float> vocab_scores;
    //max length of a single token
    unsigned int max_token_length;
    {
        FILE *file = fopen("tokenizer.bin", "rb");
        if(!file) {
            printf("couldn't load tokenizer.bin\n");
            return;
        }
        if(fread(&max_token_length, sizeof(int), 1, file)!= 1) {
            printf("failed reading\n");
            return;
        }
        int len;
        // vocab info is stored as
        // vocab_score[i]|length[i]|vocab[i]
        for(int i = 0; i < config.vocab_size; i++) {
            float score;
            int length;
            std::string token;
            if (fread(&score,sizeof(float), 1, file) != 1) {printf("read failed\n"); return;}
            vocab_scores.push_back(score);
            if (fread(&length,sizeof(int),1,file)!= 1) {printf("read failed\n"); return;}
            token.resize(static_cast<size_t>(length));
            if (fread(token.data(),1,token.size(),file)!= token.size()) {printf("read failed\n"); return;}
            vocab.push_back(std::move(token));
        }
        fclose(file);            
    }

    // Execution context/state init
    RunContext ctx;
    // Allocate memory for the context
    allocateRunContext(&ctx, &config);


    printf("%d \n", vocab.size());
    printf("bpe encoding\n");

    // process the prompt if available
    std::vector<int> prompt_tokens;
    // int cnt = 0;
    // for(auto& word: vocab) {
    //     std::cout << "vocab :" << cnt << word << std::endl;
    //     if(cnt == 20)
    //         break;
    //     cnt++;
    // }
    if (prompt != NULL) {
        //prompt_tokens.resize(config.seq_len);
        const auto start = std::chrono::steady_clock::now();
        bpe_encode(prompt, vocab, vocab_scores, config.vocab_size, max_token_length, prompt_tokens);
        const auto end = std::chrono::steady_clock::now();
        std::cout << std::endl << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << std::endl;
    }
    //print the encoded tokens
    printf("%d tokens:\n", prompt_tokens.size());
    for (int i = 0; i < prompt_tokens.size(); i++) {
        printf("%d ",prompt_tokens[i]);
    }
    printf("\n");

    //main autoregressive loop
    auto start = std::chrono::steady_clock::now();
    int next; //stores next token in sequence
    int token = 1; //1 is the token id for BOS (beginning of sentence), llama2 sentencepiece tokenizer
    int pos = 0; // position in sequence (before processing the prompt)
    printf("<s>\n");
    while (pos < steps) {

        // forward the transformer to get logits for next token
        transformer(token, pos, &config, &ctx, &weights);

    }

    if (data != MAP_FAILED) munmap(data, file_size);
    if (fd != -1) _close(fd);
    return;

        
}