/* AI integration demo: asks the local AI service to complete a prompt
 * and streams the response. Needs the AI capability:
 *   grant app ai 60
 *   wasm run ai-hello
 * Without the grant the kernel denies the request and this exits 3. */
#include "noema.h"

NOEMA_MAIN {
    const char *prompt = "User: What is Noema?\nNoema:";
    int req = noema_ai_ask(prompt, noema_strlen(prompt), 96);
    if(req == NOEMA_DENIED){
        noema_print_str("[ai-hello] ai denied: 'grant app ai 60'\n");
        return 3;
    }
    if(req < 0){
        noema_print_str("[ai-hello] ai request failed rc=");
        noema_print_int(req);
        noema_print_str(" (is a model loaded? ai status)\n");
        return 1;
    }
    noema_print_str("[ai-hello] request ");
    noema_print_int(req);
    noema_print_str(" streaming from local model:\n");
    char buf[128];
    for(;;){
        int n = noema_ai_recv(buf, (int)sizeof(buf)-1, 2000);
        if(n > 0){
            noema_print(buf, n);
        } else if(n == -1){
            noema_print_str("\n[ai-hello] generation complete\n");
            return 0;
        } else if(n == 0){
            noema_print_str("\n[ai-hello] timeout waiting for model\n");
            return 1;
        } else {
            noema_print_str("\n[ai-hello] service gone rc=");
            noema_print_int(n);
            noema_print_str("\n");
            return 1;
        }
    }
}
