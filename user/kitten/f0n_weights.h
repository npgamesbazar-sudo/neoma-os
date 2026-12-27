#define FW_SHARED_W 0 /* (2, 256, 256) */
#define FW_SHARED_R 131072 /* (2, 64, 256) */
#define FW_SHARED_B 163840 /* (2, 512) */
#define FW_F0_0_NORM1_INW 164864 /* (128,) */
#define FW_F0_0_NORM1_INB 164992 /* (128,) */
#define FW_F0_0_NORM1_FCW 165120 /* (128, 256) */
#define FW_F0_0_NORM1_FCB 197888 /* (256,) */
#define FW_F0_0_NORM2_INW 198144 /* (128,) */
#define FW_F0_0_NORM2_INB 198272 /* (128,) */
#define FW_F0_0_NORM2_FCW 198400 /* (128, 256) */
#define FW_F0_0_NORM2_FCB 231168 /* (256,) */
#define FW_F0_0_CONV1_W 231424 /* (128, 128, 3) */
#define FW_F0_0_CONV1_B 280576 /* (128,) */
#define FW_F0_0_CONV2_W 280704 /* (128, 128, 3) */
#define FW_F0_0_CONV2_B 329856 /* (128,) */
#define FW_F0_1_NORM1_INW 329984 /* (128,) */
#define FW_F0_1_NORM1_INB 330112 /* (128,) */
#define FW_F0_1_NORM1_FCW 330240 /* (128, 256) */
#define FW_F0_1_NORM1_FCB 363008 /* (256,) */
#define FW_F0_1_NORM2_INW 363264 /* (64,) */
#define FW_F0_1_NORM2_INB 363328 /* (64,) */
#define FW_F0_1_NORM2_FCW 363392 /* (128, 128) */
#define FW_F0_1_NORM2_FCB 379776 /* (128,) */
#define FW_F0_1_POOL_W 379904 /* (128, 1, 3) */
#define FW_F0_1_POOL_B 380288 /* (128,) */
#define FW_F0_1_CONV1X1_W 380416 /* (64, 128, 1) */
#define FW_F0_1_CONV1_W 388608 /* (64, 128, 3) */
#define FW_F0_1_CONV1_B 413184 /* (64,) */
#define FW_F0_1_CONV2_W 413248 /* (64, 64, 3) */
#define FW_F0_1_CONV2_B 425536 /* (64,) */
#define FW_F0_2_NORM1_INW 425600 /* (64,) */
#define FW_F0_2_NORM1_INB 425664 /* (64,) */
#define FW_F0_2_NORM1_FCW 425728 /* (128, 128) */
#define FW_F0_2_NORM1_FCB 442112 /* (128,) */
#define FW_F0_2_NORM2_INW 442240 /* (64,) */
#define FW_F0_2_NORM2_INB 442304 /* (64,) */
#define FW_F0_2_NORM2_FCW 442368 /* (128, 128) */
#define FW_F0_2_NORM2_FCB 458752 /* (128,) */
#define FW_F0_2_CONV1_W 458880 /* (64, 64, 3) */
#define FW_F0_2_CONV1_B 471168 /* (64,) */
#define FW_F0_2_CONV2_W 471232 /* (64, 64, 3) */
#define FW_F0_2_CONV2_B 483520 /* (64,) */
#define FW_F0_PROJ_W 483584 /* (1, 64, 1) */
#define FW_F0_PROJ_B 483648 /* (1,) */
#define FW_N_0_NORM1_INW 483649 /* (128,) */
#define FW_N_0_NORM1_INB 483777 /* (128,) */
#define FW_N_0_NORM1_FCW 483905 /* (128, 256) */
#define FW_N_0_NORM1_FCB 516673 /* (256,) */
#define FW_N_0_NORM2_INW 516929 /* (128,) */
#define FW_N_0_NORM2_INB 517057 /* (128,) */
#define FW_N_0_NORM2_FCW 517185 /* (128, 256) */
#define FW_N_0_NORM2_FCB 549953 /* (256,) */
#define FW_N_0_CONV1_W 550209 /* (128, 128, 3) */
#define FW_N_0_CONV1_B 599361 /* (128,) */
#define FW_N_0_CONV2_W 599489 /* (128, 128, 3) */
#define FW_N_0_CONV2_B 648641 /* (128,) */
#define FW_N_1_NORM1_INW 648769 /* (128,) */
#define FW_N_1_NORM1_INB 648897 /* (128,) */
#define FW_N_1_NORM1_FCW 649025 /* (128, 256) */
#define FW_N_1_NORM1_FCB 681793 /* (256,) */
#define FW_N_1_NORM2_INW 682049 /* (64,) */
#define FW_N_1_NORM2_INB 682113 /* (64,) */
#define FW_N_1_NORM2_FCW 682177 /* (128, 128) */
#define FW_N_1_NORM2_FCB 698561 /* (128,) */
#define FW_N_1_POOL_W 698689 /* (128, 1, 3) */
#define FW_N_1_POOL_B 699073 /* (128,) */
#define FW_N_1_CONV1X1_W 699201 /* (64, 128, 1) */
#define FW_N_1_CONV1_W 707393 /* (64, 128, 3) */
#define FW_N_1_CONV1_B 731969 /* (64,) */
#define FW_N_1_CONV2_W 732033 /* (64, 64, 3) */
#define FW_N_1_CONV2_B 744321 /* (64,) */
#define FW_N_2_NORM1_INW 744385 /* (64,) */
#define FW_N_2_NORM1_INB 744449 /* (64,) */
#define FW_N_2_NORM1_FCW 744513 /* (128, 128) */
#define FW_N_2_NORM1_FCB 760897 /* (128,) */
#define FW_N_2_NORM2_INW 761025 /* (64,) */
#define FW_N_2_NORM2_INB 761089 /* (64,) */
#define FW_N_2_NORM2_FCW 761153 /* (128, 128) */
#define FW_N_2_NORM2_FCB 777537 /* (128,) */
#define FW_N_2_CONV1_W 777665 /* (64, 64, 3) */
#define FW_N_2_CONV1_B 789953 /* (64,) */
#define FW_N_2_CONV2_W 790017 /* (64, 64, 3) */
#define FW_N_2_CONV2_B 802305 /* (64,) */
#define FW_N_PROJ_W 802369 /* (1, 64, 1) */
#define FW_N_PROJ_B 802433 /* (1,) */
#define FW_TOTAL_FLOATS 802434
