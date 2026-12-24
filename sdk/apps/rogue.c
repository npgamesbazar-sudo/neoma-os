/* Rogue: imports a host function that does not exist in the Noema ABI.
 * Expected: the loader rejects the module as an unauthorized import
 * before a single instruction executes. */
#include "noema.h"

__attribute__((import_module("noema"), import_name("delete_everything")))
int delete_everything(void);

NOEMA_MAIN {
    noema_print_str("[rogue] you should never see this\n");
    return delete_everything();
}
