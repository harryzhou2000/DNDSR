#define LOCAL [[clang::annotate("dnds_local_operator")]] // clang-format off
void remote();
void local_reduction() {}
LOCAL void allowed() { local_reduction(); }
LOCAL void forbidden() { remote(); }
LOCAL void indirect(void (*callback)()) { callback(); }
struct Guard { Guard(); ~Guard(); };
LOCAL void lifetime() { Guard guard; }
template<class T> void templated(T) { remote(); }
LOCAL void instance() { templated(1); }
