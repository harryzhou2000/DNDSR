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
void register_callback() { auto body = [] { remote(); }; (void)body; }
LOCAL void outer() { auto body = [](auto i) { remote(); }; body(1); }
LOCAL void captured() { auto body = [x = (remote(), 1)] { return x; }; (void)body; }
void same_signature() { auto first = [] { remote(); }; auto second = [] {}; }
