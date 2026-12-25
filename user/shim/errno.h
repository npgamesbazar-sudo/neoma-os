#ifndef NOEMA_SHIM_ERRNO_H
#define NOEMA_SHIM_ERRNO_H
int *__noema_errno_location(void);
#define errno (*__noema_errno_location())
#define EPERM 1
#define ENOENT 2
#define EINTR 4
#define EIO 5
#define ENOMEM 12
#define EACCES 13
#define EFAULT 14
#define EINVAL 22
#define EDOM 33
#define ERANGE 34
#define ENOSYS 38
#define ETIMEDOUT 110
#endif
