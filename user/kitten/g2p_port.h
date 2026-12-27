/* G2P pack lookup + tokenizer (freestanding-friendly).
 * Pack NKTG1: sorted word -> phoneme id bytes.
 */
#ifndef KITTEN_G2P_PORT_H
#define KITTEN_G2P_PORT_H
/* Returns phoneme ids for word (lowercase), or -1 if OOV.
 * ids buffer must hold >=32. */
int g2p_lookup(const unsigned char *pack, unsigned pack_len,
               const char *word, int word_len, unsigned char *ids,
               const void *state);
/* Build word index into caller buffer (idx_cap entries) +
 * 12-byte state struct; must precede lookup/tokenize. */
int g2p_index(const unsigned char *pack,unsigned pack_len,
              unsigned *idx_off,unsigned idx_cap,void *state);
/* Tokenize text to Kitten ids using pack + custom table.
 * Returns token count incl BOS/EOS 0, or -1 on overflow.
 * OOV words use crude letter rules (documented limit). */
int g2p_tokenize(const unsigned char *pack, unsigned pack_len,
                 const char *text, int *ids, int max_ids,
                 const void *state);
#endif
