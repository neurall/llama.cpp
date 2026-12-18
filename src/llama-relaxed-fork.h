#pragma once
// a statistic one side writes and other threads read without its lock (the upload workers' rates under the upload queue lock, read by the planner on the
// decode thread; counters several workers add to). Relaxed loads and stores: a plain move on x86 and ARM, no fence, no lock. A reader may see a value one
// update old, which every reader of these statistics already takes; what it never sees is a torn or invented value (ThreadSanitizer, tsan_preheat
// 2026-12-15: gbs_link, n_uploads, cs_n_cp). Writers that read-modify-write a float (an EMA) must be serialized by their own lock; integer counters
// can use ++ and += from any thread (fetch_add).
#include <atomic>
#include <type_traits>

template <class T> struct relaxed_fork {
    static_assert(std::is_arithmetic<T>::value, "relaxed_fork holds a number");
    std::atomic<T> v;
    relaxed_fork() : v(T()) {}
    explicit relaxed_fork(T x) : v(x) {}   // explicit: a ternary of a number and a statistic stays a number
    relaxed_fork(const relaxed_fork & o) : v(o.load()) {}
    relaxed_fork & operator=(T x) { v.store(x, std::memory_order_relaxed); return *this; }
    relaxed_fork & operator=(const relaxed_fork & o) { return *this = o.load(); }
    operator T() const { return v.load(std::memory_order_relaxed); }
    T load() const { return v.load(std::memory_order_relaxed); }
    template <class U = T, class = typename std::enable_if<std::is_integral<U>::value>::type>
    T operator++(int) { return v.fetch_add(1, std::memory_order_relaxed); }
    template <class U = T, class = typename std::enable_if<std::is_integral<U>::value>::type>
    T operator++() { return v.fetch_add(1, std::memory_order_relaxed) + 1; }
    template <class U = T, class = typename std::enable_if<std::is_integral<U>::value>::type>
    relaxed_fork & operator+=(T x) { v.fetch_add(x, std::memory_order_relaxed); return *this; }
    template <class U = T, class = typename std::enable_if<std::is_integral<U>::value>::type>
    relaxed_fork & operator-=(T x) { v.fetch_sub(x, std::memory_order_relaxed); return *this; }
};
