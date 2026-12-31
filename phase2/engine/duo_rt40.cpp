// In the original runs these model-facing strings were Chinese; they are translated here, so this file documents the architecture and is not byte-compatible with the trained adapters.
// English punctuation, stop words and prompt markers approximate the original language-specific rules.
// r40: one native assistant stream on seq 1, committed history on seq 0.
#ifndef RT40_SELFTEST
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"          // g34: PERCEPT IMG lines (images through the mmproj); stock llama.cpp tools/mtmd, link -lmtmd
#include "mtmd-helper.h"   // g34
#endif
#include <cmath>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>   // g32
#include <ctime>    // g32
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <map>
#include <random>
#include <set>
#include <thread>
#include <algorithm>
#include <unistd.h>   // g33: write() for whole-line log appends
#include <optional>
#include <cerrno>
#ifdef __linux__
#include <sys/inotify.h>
#include <poll.h>
#endif

// r40zc: elapsed time drives deadlines. Only calendar formatting adds the epoch.
struct InputClock {
    bool enabled=false, started=false;
    double seconds=0;
    time_t epoch=0;
    double fraction=0;
    bool configure() {
        const char *mode=getenv("RT40_CLOCK");
        if (!mode || !*mode || !strcmp(mode,"wall")) return true;
        if (strcmp(mode,"input")) return false;
        enabled=true;
        epoch=time(nullptr);
        const char *iso=getenv("RT40_CLOCK_START");
        if (!iso || !*iso) return true;
        tm t{};
        const char *p=strptime(iso,"%Y-%m-%dT%H:%M:%S",&t);
        if (!p) p=strptime(iso,"%Y-%m-%d %H:%M:%S",&t);
        if (!p) return false;
        if (*p=='.') {
            if (!isdigit((unsigned char)p[1])) return false;
            double place=.1;
            while (isdigit((unsigned char)*++p)) { fraction+=(*p-'0')*place; place*=.1; }
        }
        const tm original=t;
        t.tm_isdst=-1;
        if (!*p) epoch=mktime(&t);
        else {
            int offset=0;
            if (strcmp(p,"Z")) {
                int h,m,n=0;
                if ((*p!='+' && *p!='-') || strlen(p)!=6 ||
                    sscanf(p+1,"%2d:%2d%n",&h,&m,&n)!=2 || n!=5 ||
                    h<0 || h>23 || m<0 || m>59) return false;
                offset=(*p=='-'?-1:1)*(h*3600+m*60);
            }
            epoch=timegm(&t)-offset;
        }
        return t.tm_year==original.tm_year && t.tm_mon==original.tm_mon &&
               t.tm_mday==original.tm_mday && t.tm_hour==original.tm_hour &&
               t.tm_min==original.tm_min && t.tm_sec==original.tm_sec;
    }
    void reset() { started=false; seconds=0; }
    bool advance(const std::string &line) {
        if (!enabled || (line!="TICK" && line.rfind("TICK\t",0)!=0)) return false;
        if (line.size()<=5) throw std::runtime_error("missing TICK seconds");
        const char *p=line.c_str()+5;
        char *end;
        errno=0;
        double x=strtod(p,&end);
        if (line.find_first_not_of("0123456789.eE+-",5)!=std::string::npos ||
            errno || end==p || end!=line.data()+line.size() || !std::isfinite(x) ||
            x<0 || x>253402300799.0 || (started && x<=seconds))
            throw std::runtime_error("invalid or non-increasing TICK: "+line);
        seconds=x; started=true;
        return true;
    }
    time_t calendar() const { return epoch+time_t(std::floor(seconds+fraction)); }
};
static InputClock input_clock;
#ifdef RT40_SELFTEST
static double fake_now=-1; // r40j
#endif
static double now_s() {
    if (input_clock.enabled) return input_clock.seconds;
#ifdef RT40_SELFTEST
    if (fake_now>=0) return fake_now; // r40j
#endif
    static auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
static std::string jesc(const std::string &s) {
    std::string o; for (unsigned char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if (c == '\n') o += "\\n"; else if (c < 0x20) {} else o += c; } return o;
}

// g39 BEGIN tools (build with -I/path/to/llama.cpp/vendor)
#include <nlohmann/json.hpp>
#include <sstream>
#include <deque>
namespace g39 {
using namespace std;
using Json = nlohmann::json;
static string event_line(const string &kind,const string &text,const string &extra) {
    char head[96];
    if (input_clock.enabled) snprintf(head,sizeof head,"{\"t\": %.17g, \"kind\": \"",now_s());
    else snprintf(head, sizeof head, "{\"t\": %.2f, \"kind\": \"", now_s());   // g33
    // r40v: preserve tabs and other JSON control bytes in the coach's text.
    string quoted=(kind=="inner" || kind=="inner_say") ? Json(text).dump() : "\""+jesc(text)+"\"";
    return head+jesc(kind)+"\", \"text\": "+quoted+extra+"}\n";
}
const string start = "<|start|>assistant", message = "<|message|>";
// g39l Keep attribution out of echo checks, retrieval and the logged text.
struct Heard {
    string text, who="user";
    string prefix() const { return who=="user" ? "" : "("+(who=="coach" ? "coach model" : who)+")"; }
    string body(const string &stamp,const string &bare) const {
        return stamp+text.substr(0,text.size()-bare.size())+prefix()+bare;
    }
    string fields() const { return ", \"who\": "+Json(who).dump(-1,' ',false,Json::error_handler_t::replace); }
};
Heard inbox_line(const string &line) {
    if (!line.empty() && line.front()=='{') {
        auto j=Json::parse(line,nullptr,false);
        if (j.is_object() && j["text"].is_string())
            return {j["text"].get<string>(),j["who"].is_string()?j["who"].get<string>():"user"};
    }
    return {line};
}
struct Call {
    string name, header, body, end;
    Json args = Json::object();
};
bool parse(const string &raw, Call &out) {
    Call c;
    size_t pos=0;
    auto take=[&](const string &s) {
        if (raw.compare(pos,s.size(),s)) return false;
        pos+=s.size();
        return true;
    };
    auto until=[&](const string &s,string &value) {
        size_t i=raw.find(s,pos);
        if (i==string::npos) return false;
        value=raw.substr(pos,i-pos);
        pos=i+s.size();
        return true;
    };
    if (!take(start+" to=") || !until(message,c.name) || c.name.empty()) return false;
    c.header=raw.substr(0,pos);
    if (!take("<atem:function_calls>\n<atem:invoke name=\""+c.name+"\">\n")) return false;
    while (take("<atem:parameter name=\"")) {
        string key,val;
        if (!until("\">",key) || key.empty() || key.find_first_of("\"<>\n")!=string::npos ||
            c.args.contains(key) || !until("</atem:parameter>\n",val)) return false;
        c.args[key]=val;
    }
    if (!take("</atem:invoke>\n</atem:function_calls>")) return false;
    c.body=raw.substr(c.header.size(),pos-c.header.size());
    c.end=raw.substr(pos);
    if (c.end!="<|eom|>" && c.end!="<|eot|>") return false;
    out=c;
    return true;
}
string escape_special(string text) {
    for (string tag:{"<|","<image>","<video>"}) {
        size_t p=0;
        while ((p=text.find(tag,p))!=string::npos) text.insert(++p," ");
    }
    return text;
}
pair<string,string> result(const string &name,string text) {
    text=escape_special(std::move(text));
    return {"<|start|>tool "+name+message,"<tool_output name=\""+name+"\">\n"+text+"\n</tool_output>"};
}
// r40x: match compile_single.atem, including argument order and json.dumps spacing.
using Ordered = nlohmann::ordered_json;
string json_value(const Ordered &v) {
    if (!v.is_structured()) return v.dump();
    string out=v.is_array()?"[":"{";
    for (auto it=v.begin();it!=v.end();++it) {
        if (it!=v.begin()) out+=", ";
        if (v.is_object()) out+=Json(it.key()).dump()+": ";
        out+=json_value(*it);
    }
    return out+(v.is_array()?"]":"}");
}
string check_arg(const Ordered &v,const Json &schema,string path) {
    string type=schema.value("type","");
    if (!(type.empty() || type==v.type_name() || (type=="integer" && v.is_number_integer())))
        return "expected "+type+" at "+path;
    if (v.is_array() && schema.contains("items"))
        for (auto &item:v) {
            auto err=check_arg(item,schema.at("items"),path+"[]");
            if (!err.empty()) return err;
        }
    if (v.is_object()) {
        for (string key:schema.value("required",vector<string>{}))
            if (!v.contains(key)) return "missing "+path+"."+key;
        auto props=schema.value("properties",Json::object());
        for (auto it=v.begin();it!=v.end();++it) {
            string field=path+"."+it.key();
            if (!props.contains(it.key())) {
                if (!schema.value("additionalProperties",true)) return "unexpected "+field;
                continue;
            }
            auto err=check_arg(*it,props.at(it.key()),field);
            if (!err.empty()) return err;
        }
    }
    return "";
}
struct Tools {
    vector<string> names;
    map<string,Json> parameters;
    string render_call(const string &n,const Ordered &args,Call &c) const {
        auto schema=parameters.find(n);
        if (schema==parameters.end()) return "unknown tool";
        if (!args.is_object()) return "args must be an object";
        string err=check_arg(args,schema->second,"args");
        if (!err.empty()) return err;
        string raw=start+" to="+n+message+"<atem:function_calls>\n<atem:invoke name=\""+n+"\">\n";
        Json expected=Json::object();
        for (auto it=args.begin();it!=args.end();++it) {
            if (it.key().find_first_of("\"'&<>\r\n")!=string::npos) return "invalid parameter name";
            string val=escape_special(it->is_string()?it->get<string>():json_value(*it));
            expected[it.key()]=val;
            raw+="<atem:parameter name=\""+it.key()+"\">"+val+"</atem:parameter>\n";
        }
        raw+="</atem:invoke>\n</atem:function_calls><|eot|>";
        if (!parse(raw,c) || c.args!=expected) return "invalid ATEM block";
        return "";
    }
    string pending, name, pending_fields; // r40zb: exact tool_call fields for subsequent receipts
    double deadline=0, wait=20;
    // r40u: zero restores rt40t's silent, shared TOOL_MAX window.
    bool cap_visible=!getenv("RT40_CAP_VISIBLE") || atoi(getenv("RT40_CAP_VISIBLE"))!=0;
    int cap=4, goal_cap=12;
    map<string,deque<double>> sent;
    streamoff offset=0;
    // g39h Engine time only. Never compare a bridge timestamp to the local clock.
    streamoff progress_offset=0;
    string batch;
    double next_progress=0; // r40
    void collect(const string &dir,double now) {
        if (pending.empty() || now>=deadline) return;
        ifstream f(dir+"/tool_progress.jsonl",ios::binary);
        f.seekg(progress_offset);
        string line;
        while (getline(f,line) && !f.eof()) {
            progress_offset+=line.size()+1;
            auto r=Json::parse(line,nullptr,false);
            if (!r.is_object() || r["id"]!=pending || r["name"]!=name ||
                !r["text"].is_string() || !r["kind"].is_string()) continue;
            string k=r["kind"], t=r["text"];
            if ((k!="search" && k!="open" && k!="read" && k!="note") ||
                t.find_first_not_of(" \t\r\n")==string::npos) continue;
            deadline=now+wait;
            batch+=(batch.empty()?"(Search in progress) ":"\n")+k+": "+t;
            // JSON parsing validated UTF-8. Clip at a code point boundary.
            int chars=0;
            for (size_t i=0;i<batch.size();++i)
                if ((batch[i]&0xc0)!=0x80 && ++chars>400) { batch.resize(i); break; }
        }
    }
    bool progress(double now,string &text) {
        if (pending.empty() || batch.empty() || now<next_progress) return false;
        text.swap(batch); batch.clear();
        next_progress=now+2;
        return true;
    }
    bool enabled() const { return !names.empty(); }
    string system_prompt(string sys) {
        if (!getenv("TOOLS") || !atoi(getenv("TOOLS"))) return sys;
        const char *path=getenv("TOOLS_SYS");
        ifstream f(path?path:"");
        if (!f) throw runtime_error("TOOLS=1 requires a readable TOOLS_SYS");
        string defs((istreambuf_iterator<char>(f)),{});
        defs.erase(defs.find_last_not_of(" \r\t\n")+1);
        istringstream lines(defs);
        string line;
        while (getline(lines,line) && line!="// Function schemas") {}
        while (getline(lines,line) && !line.empty()) {
            auto schema=Json::parse(line);
            string n=schema.at("name");
            if (n.empty() || n.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=string::npos ||
                n=="self" || n=="user" || n=="commentary") throw runtime_error("invalid tool name");
            names.push_back(n);
            parameters[n]=schema.value("parameters",Json::object());
        }
        if (!enabled()) throw runtime_error("TOOLS_SYS missing function schemas");
        sys += defs+"\n\n"; // r40
        if (getenv("TOOL_WAIT")) wait=stod(getenv("TOOL_WAIT"));
        if (getenv("TOOL_MAX")) cap=stoi(getenv("TOOL_MAX"));
        if (cap_visible && getenv("TOOL_MAX_SET_GOAL")) goal_cap=stoi(getenv("TOOL_MAX_SET_GOAL"));
        if (!isfinite(wait) || wait<0 || cap<0 || goal_cap<0) throw runtime_error("invalid tool limits");
        return sys;
    }
    string bucket(const string &tool) const { return cap_visible?tool:""; }
    bool capped(double now,const string &tool) {
        auto it=sent.find(bucket(tool));
        int limit=cap_visible && tool=="set_goal"?goal_cap:cap;
        if (it==sent.end()) return limit==0;
        auto &times=it->second;
        while (!times.empty() && now-times.front()>=60) times.pop_front();
        return (int)times.size()>=limit;
    }
    bool capped(double now) { return capped(now,name); }
    static Json request(const Call &c,const string &by) {
        // Keep IDs unique across resets even when several requests share a tick.
        static uint64_t serial=0;
        string id=(input_clock.enabled ? "tick-"+to_string(now_s())+"-"+to_string(++serial)
                                        : to_string(chrono::system_clock::now().time_since_epoch().count()))+"-"+to_string(getpid());
        return {{"id",id},{"name",c.name},{"args",c.args},{"by",by}};
    }
    static string event_fields(const string &request) {
        return ", "+request.substr(1,request.size()-2);
    }
    Json issue(const Call &c,double now,const string &by="self") {
        if (!pending.empty() || capped(now,c.name)) throw logic_error("tool busy or capped");
        auto issued=request(c,by);
        pending=issued.at("id").get<string>();
        pending_fields=event_fields(issued.dump());
        next_progress=now; batch.clear(); // g39h
        name=c.name; deadline=now+wait; sent[bucket(name)].push_back(now);
        return issued;
    }
    bool poll(const string &dir,double now,string &text) {
        if (pending.empty()) return false;
        if (now>=deadline) { text="(Timeout, no result)"; return true; }
        ifstream f(dir+"/tool_results.jsonl",ios::binary);
        string line;
        f.seekg(offset);
        while (getline(f,line) && !f.eof()) {
            offset+=line.size()+1;
            auto r=Json::parse(line,nullptr,false);
            if (r.is_object() && r["id"]==pending && r["name"]==name && r["text"].is_string()) {
                text=r["text"].get<string>(); return true;
            }
        }
        return false;
    }
};
} // g39 END tools

// g35: BEGIN say filter (self-contained; rt35_selftest.cpp builds this block alone, cut out with sed between the BEGIN / END lines)
// g35: Speech on its way to the mouth. Raw speech text goes in (whole UTF-8 characters, any piece size); out comes text
// g35: with no markdown and no raw newline. A newline is a sentence break: "." is added when the line does not already
// g35: end in punctuation. Leading # / - / * markers, **, __, backticks, $ / $$, \[ \] \( \) are dropped, the words kept.
// g35: A ``` fenced block is never spoken: it is collected whole into `shown` (an unclosed fence runs to the end).
// g35: The current line is cleaned as it grows; only a tail that could still change (an undecided line start, a lone
// g35: * _ \, trailing spaces) is held back, so the streamed output equals flat() of the same text.
struct SayFilter {   // g35
    std::string line;            // g35: raw text of the current line (after the last newline)
    size_t line_out = 0;         // g35: bytes of the current cleaned line already emitted
    bool in_code = false, sep_space = false; std::string code;
    // r40o: keep display text separate from the exact fenced source. The byte
    // offset is used when the whole utterance has one playback receipt.
    struct Shown { std::string text, raw; size_t offset; };
    std::string fence;
    size_t spoken = 0;
    std::vector<Shown> shown;   // g35: shown = finished code blocks, taken by the caller
    void reset() { line.clear(); line_out = 0; in_code = false; sep_space = false; code.clear(); shown.clear(); fence.clear(); spoken = 0; // r40o
    }   // g35
    static bool ws(char c) { return c == ' ' || c == '\t' || c == '\r'; }   // g35
    // g35: bytes of leading markup to drop; -1 = not decided yet (partial line of markers only), -2 = a ``` fence line
    static int lead(const std::string &l, bool complete) {   // g35
        size_t i = 0; while (i < l.size() && ws(l[i])) i++;   // g35
        if (l.compare(i, 3, "```") == 0) return -2;   // g35
        size_t j = i; while (j < l.size() && std::string("#-*`_= \t\r").find(l[j]) != std::string::npos) j++;   // g35
        if (j == l.size()) {   // g35: only markers so far
            if (!complete) return -1;   // g35
            bool rule = true; int n = 0; for (size_t k = i; k < l.size(); k++) if (!ws(l[k])) { n++; if (std::string("-*_=").find(l[k]) == std::string::npos) rule = false; }   // g35
            if (rule && n >= 3) return (int)l.size();   // g35: --- / *** / ___ rule line: nothing to say
        }   // g35
        j = i; while (j < l.size() && l[j] == '#') j++;   // g35
        if (j > i && j - i <= 6) { while (j < l.size() && ws(l[j])) j++; return (int)j; }   // g35: heading, with or without the space
        if (i + 1 < l.size() && (l[i] == '-' || l[i] == '*') && ws(l[i + 1])) { j = i + 2; while (j < l.size() && ws(l[j])) j++; return (int)j; }   // g35: bullet
        return (int)i;   // g35
    }   // g35
    // g35: the inline filter; with !complete it stops before a char whose meaning depends on the next one
    static std::string clean(const std::string &s, bool complete) {   // g35
        std::string o; size_t k = 0;   // g35
        while (k < s.size()) {   // g35
            const char c = s[k];   // g35
            if (c == '`' || c == '$') { k++; continue; }   // g35: inline code ticks, $ / $$ math
            if (c == '*' || c == '_' || c == '\\') {   // g35
                if (k + 1 >= s.size()) { if (!complete) break; o += c; k++; continue; }   // g35
                const char d = s[k + 1];   // g35
                if (c != '\\' && d == c) { k += 2; continue; }   // g35: ** / __
                if (c == '\\' && (d == '[' || d == ']' || d == '(' || d == ')')) { k += 2; continue; }   // g35: \[ \] \( \)
            }   // g35
            o += c; k++;   // g35
        }   // g35
        return o;   // g35
    }   // g35
    static bool ends_punct(const std::string &s) {   // g35: last character is sentence / clause punctuation
        size_t k = s.size(); while (k > 0 && ((unsigned char)s[k - 1] & 0xC0) == 0x80) k--; if (k == 0) return false; k--;   // g35
        const std::string last = s.substr(k);   // g35
        for (const char *p : {".", "!", "?", ";", ":", ",", "~", "-"}) if (last == p) return true;
        return false;   // g35
    }   // g35
    std::string emit(const std::string &cl) {   // g35: the new part of the cleaned current line
        std::string e = cl.size() > line_out ? cl.substr(line_out) : std::string();   // g35
        if (!e.empty() && line_out == 0 && sep_space && (unsigned char)e[0] < 0x80) e = " " + e;   // g35: "Hello." + "World" keeps a space
        if (!e.empty()) sep_space = false;   // g35
        line_out = std::max(line_out, cl.size()); return e;   // g35
    }   // g35
    static std::string trim_r(std::string s) { while (!s.empty() && ws(s.back())) s.pop_back(); return s; }   // g35
    std::string partial() {   // g35
        if (in_code) return "";   // g35
        const int ld = lead(line, false); if (ld < 0) return "";   // g35
        return emit(trim_r(clean(line.substr(ld), false)));   // g35
    }   // g35
    std::string end_line(bool final) {   // g35: the line is complete (newline seen, or the utterance ended)
        std::string e; const int ld = lead(line, true);   // g35
        // r40o: capture before trimming for shown, including both fence lines.
        if (in_code || ld == -2) {
            fence += line;
            if (!final) fence += "\n";
            if (!in_code) { in_code = !final; code.clear(); }
            else if (ld == -2) {
                while (!code.empty() && code.back() == '\n') code.pop_back();
                shown.push_back({code, fence, spoken});
                code.clear(); fence.clear(); in_code = false;
            } else { code += line; if (!final) code += "\n"; }
        }
        else {   // g35
            const std::string cl = trim_r(clean(line.substr(ld), true)); e = emit(cl);   // g35
            if (!final && !cl.empty()) { if (!ends_punct(cl)) { e += "."; sep_space = true; } else sep_space = (unsigned char)cl.back() < 0x80; }   // g35: newline = sentence break
        }   // g35
        if (final && in_code) { // r40o
            while (!code.empty() && code.back() == '\n') code.pop_back();
            if (!code.empty()) shown.push_back({code, fence, spoken});
            fence.clear(); code.clear(); in_code = false;
        }   // g35: an unclosed fence: the rest was code
        spoken += e.size(); // r40o: include punctuation inserted on line breaks
        line.clear(); line_out = 0; return e;   // g35
    }   // g35
    std::string feed(const std::string &piece, bool final) {   // g35: returns the text newly ready for the mouth
        std::string e;   // g35
        for (char c : piece) { if (c == '\n') e += end_line(false); else line += c; }   // g35
        if (final) e += end_line(true);
        else { auto add = partial(); spoken += add.size(); e += add; } // r40o   // g35
        return e;   // g35
    }   // g35
    static std::string flat(const std::string &s) { SayFilter f; return f.feed(s, true); }   // g35: whole text at once (receipts from the mouth)
};   // g35
// g35: END say filter

// g36: BEGIN clause splitter (self-contained after the g35 say filter; rt36_selftest.cpp builds both blocks alone, cut out with sed)
// g36: clause_protocol_v1 section 1 / section 6 (CLAUSE=1). Clauses are cut on text that already went through SayFilter; a raw line
// g36: break is a clause end, a fenced code block is its own item (shown). Lengths count UTF-8 code points.
struct ClauseItem { bool code; std::string text; int rev = 0; std::string raw = {}; size_t offset = 0; }; // r40o   // g36: a finished clause, or a code block for "shown" // g38b:
struct ClauseCut {   // g36
    int input_rev = 0, cur_rev = 0; // g38b:
    int FIRST_MIN = 4, MIN = 16, MAX = 48, HARD = 64;   // g36: CLAUSE_FIRST_MIN / CLAUSE_MIN / CLAUSE_MAX / CLAUSE_HARD
    std::string cur, hold; int n = 0, k = 0; bool closing = false; std::vector<ClauseItem> out;   // g36: k = clauses produced in this utterance; hold = a , : . right after a digit (3.5 / 1,000 / 10:30), decided by the next char
    void reset() { cur.clear(); hold.clear(); n = 0; k = 0; closing = false; out.clear(); }   // g36
    static uint32_t cp_of(const std::string &ch) {   // g36
        const unsigned char c = ch[0]; const int m = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;   // g36
        uint32_t cp = m == 1 ? c : c & (0xFF >> (m + 1)); for (int i = 1; i < m && i < (int)ch.size(); i++) cp = (cp << 6) | (ch[i] & 0x3F); return cp;   // g36
    }   // g36
    static bool one_of(const std::string &ch, std::initializer_list<const char *> l) { for (const char *p : l) if (ch == p) return true; return false; }   // g36
    static bool terminal(const std::string &ch) { return one_of(ch, {".", "!", "?", ";"}); }   // g36: section 1 ends a clause
    static bool soft(const std::string &ch) { return one_of(ch, {",", ":"}); }   // g36: section 1 ends a clause after MIN (first clause FIRST_MIN)
    static bool opening(const std::string &ch) { return one_of(ch, {"(", "[", "{", "\"", "'"}); }   // g36: never a cut point
    static bool trailing(const std::string &ch) { return terminal(ch) || one_of(ch, {")", "]", "}", "\"", "'", "~"}); }   
    static bool space(const std::string &ch) { return ch == " " || ch == "\t" || ch == "\r" || ch == "\xE3\x80\x80"; }   // g36
    static bool punct_cp(uint32_t cp) {   // g36: punctuation or space (for "any punctuation", the empty check and the repeat normaliser)
        if (cp < 0x80) return ispunct((int)cp) || isspace((int)cp);   // g36
        return (cp >= 0xA0 && cp <= 0xBF) || (cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFE10 && cp <= 0xFE1F) || (cp >= 0xFE30 && cp <= 0xFE4F) ||   // g36
               (cp >= 0xFF01 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) || (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65);   // g36
    }   // g36
    static std::vector<std::string> chars(const std::string &s) {   // g36: whole UTF-8 characters
        std::vector<std::string> v; size_t i = 0;   // g36
        while (i < s.size()) { const unsigned char c = s[i]; const size_t m = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4; v.push_back(s.substr(i, m)); i += m; }   // g36
        return v;   // g36
    }   // g36
    void emit() {   // g36: the current clause is finished; an empty one (spaces / punctuation only) is not sent (section 1)
        while (!cur.empty() && (cur.back() == ' ' || cur.back() == '\t' || cur.back() == '\r')) cur.pop_back();   // g36
        bool content = false; for (auto &ch : chars(cur)) if (!punct_cp(cp_of(ch))) { content = true; break; }   // g36
        if (content) { out.push_back({false, cur, cur_rev}); k++; }   // g36 // g38b:
        cur.clear(); n = 0; closing = false;   // g36
    }   // g36
    void put(const std::string &ch, bool no_hold = false) {   // g36: one character of filtered text
        if (!hold.empty()) {   // g36
            const std::string h = hold; hold.clear();   // g36
            if (ch.size() == 1 && isdigit((unsigned char)ch[0])) { cur += h; n++; } else put(h, true);   // g36: 3.5 stays one number; else the held char is ordinary punctuation
        }   // g36
        if (closing) { if (trailing(ch)) { cur += ch; n++; return; } emit(); }   // g36
        if (cur.empty() && space(ch)) return;   // g36: a clause never starts with a space
        if (!no_hold && ch.size() == 1 && (ch[0] == ',' || ch[0] == ':' || ch[0] == '.') && !cur.empty() && isdigit((unsigned char)cur.back())) { hold = ch; return; }   // g36
        if (cur.empty()) cur_rev = input_rev; // g38b:
        const int before = n; cur += ch; n++;   // g36: before = characters the clause already has
        if (terminal(ch)) closing = true;   // g36
        else if (soft(ch) && before >= (k == 0 ? FIRST_MIN : MIN)) closing = true;   // g36: section 1 first clause: FIRST_MIN
        else if (before >= MAX && punct_cp(cp_of(ch)) && !space(ch) && !opening(ch)) closing = true;   // g36: section 1 at MAX: the next punctuation of any kind
        else if (n >= HARD) closing = true;   // g36: section 1 forced cut
    }   // g36
    void text(const std::string &s) { for (auto &ch : chars(s)) put(ch); }   // g36: filtered text, whole characters
    void brk() { if (!hold.empty()) { const std::string h = hold; hold.clear(); put(h, true); } if (!cur.empty()) emit(); }   // g36: a raw line break ends the clause (section 1); also the end of the utterance
};   // g36
// g36: SayFilter + ClauseCut on one raw speech piece. Each raw line break is fed separately so the clause ends exactly
// g36: there (the filter's output is the same as one feed of the whole piece). Returns the filtered text (for say_tok);
// g36: clauses and code blocks are appended to cc.out in their order.
static std::string g36_feed(SayFilter &f, ClauseCut &cc, const std::string &raw, bool final) {   // g36
    std::string all; size_t a = 0;   // g36
    while (true) {   // g36
        const size_t nl = raw.find('\n', a); const bool last = nl == std::string::npos;   // g36
        const std::string e = f.feed(raw.substr(a, last ? std::string::npos : nl + 1 - a), final && last); all += e; cc.text(e);   // g36
        for (auto &c : f.shown) { cc.brk(); cc.out.push_back({true, c.text, 0, c.raw}); } // r40o
        f.shown.clear();   // g36: code is never inside a clause
        if (last) break;   // g36
        cc.brk(); a = nl + 1;   // g36
    }   // g36
    if (final) cc.brk();   // g36
    return all;   // g36
}   // g36
static std::string g36_join(const std::string &a, const std::string &b) {   // g36: clauses back into one text: a space only between two ASCII ends ("Hello," + "world")
    if (a.empty() || b.empty()) return a + b;   // g36
    return ((unsigned char)a.back() < 0x80 && a.back() != ' ' && (unsigned char)b[0] < 0x80) ? a + " " + b : a + b;   // g36
}   // g36
// g36: END clause splitter

// r40b: only a retried header samples. Keep the original greedy path otherwise.
static int pick40(const float *p,int n,bool retry_header,int exclude=-1) {
    // r40r: exclude before top-k, without changing the logits seen by HEAD_PROBE.
    if (exclude>=0 && exclude<n && n>1) {
        std::vector<float> filtered(p,p+n);
        filtered[exclude]=-INFINITY;
        return pick40(filtered.data(),n,retry_header);
    }
    if (!retry_header) return int(std::max_element(p,p+n)-p);
    static std::mt19937 rng(std::random_device{}());
    std::vector<int> ids(n);
    for (int i=0;i<n;++i) ids[i]=i;
    int k=std::min(40,n);
    std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),[&](int a,int b){ return p[a]>p[b]; });
    std::vector<double> weights(k);
    static const double T=getenv("RT40_TEMP")?atof(getenv("RT40_TEMP")):0.7; // r40m: one sampling temperature for headers and text
    for (int i=0;i<k;++i) weights[i]=std::exp((p[ids[i]]-p[ids[0]])/T);
    return ids[std::discrete_distribution<int>(weights.begin(),weights.end())(rng)];
}

// r40r: shared with the CPU event ledger. Positions are exclusive ends.
static bool expired_thought(const std::string &kind,bool gone,int end,int trunk_end,int recent) {
    return (kind=="thought" || kind=="note") && !gone && end<=trunk_end-recent;
}

// r40f: native little-endian HID1 (<4sIIIQdii24s), seq 0 trunk, 1 branch.
namespace r40 {
struct HiddenHeader {
    char magic[4]={'H','I','D','1'};
    uint32_t layer=0, dim=0, reserved=0;
    uint64_t count=0;
    double time=0;
    int32_t pos=0, seq=0;
    char event[24]={};
};
static_assert(sizeof(HiddenHeader)==64 && sizeof(float)==4);
struct Hidden {
    HiddenHeader head;
    // r40n: one pending snapshot and publication clock shared by all layers.
    struct Layer {
        uint32_t id;
        std::string name,path;
        std::vector<float> row,latest;
        bool got=false;
    };
    std::vector<Layer> outputs;
    bool last_layer=false,active=false,dirty=false,warned=false;
    double period=.5,due=0;
    bool immediate=false; // r40z: publish every committed last row, even within one beat

    bool configure(const std::string &dir,int layers,int dim) {
        const char *s=getenv("HID_LAYER");
        if (!s) return true;
        char *end;
        const bool multi=strchr(s,',')!=nullptr;
        for (;;) {
            long layer=strtol(s,&end,10);
            if (end==s || (*end && *end!=',') || layer<0 || layer>=layers || dim<=0) return false;
            for (const auto &out:outputs) if (out.id==layer) return false;
            auto id=std::to_string(layer);
            outputs.push_back({uint32_t(layer),"l_out-"+id,dir+(multi?"/hidden_L"+id+".bin":"/hidden.bin"),
                               std::vector<float>(dim),std::vector<float>(dim)});
            last_layer |= layer==layers-1;
            if (!*end) break;
            s=end+1;
        }
        if (const char *ms=getenv("HID_EVERY_MS")) {
            period=strtod(ms,&end)/1000;
            if (end==ms || *end || !std::isfinite(period) || period<0) return false;
        }
        head.layer=outputs.front().id; head.dim=dim;
        due=period;
        return true;
    }
    void begin() {
        active=!outputs.empty();
        for (auto &out:outputs) out.got=false;
    }
    Layer *wants(const char *tensor) {
        if (active) for (auto &out:outputs) if (out.name==tensor) return &out;
        return nullptr;
    }

    // r40f: Muse-Glimmer l_out is [n_embd, tokens]. Read one strided row only.
    template<class Read>
    void capture(Layer &out,bool f32,int64_t width,int64_t rows,size_t stride,Read read) {
        out.got=f32 && width==head.dim && rows>0 && stride>=width*sizeof(float);
        if (out.got) read(out.row.data(),(rows-1)*stride,width*sizeof(float));
    }
    void finish(int seq,int pos,const std::string &event,double t) {
        active=false;
        for (auto &out:outputs) if (!out.got) {
            if (!warned) fprintf(stderr,"HID: missing or invalid %s row\n",out.name.c_str());
            warned=true; return;
        }
        for (auto &out:outputs) out.latest.swap(out.row);
        head.seq=seq; head.pos=pos; head.time=t;
        memset(head.event,0,sizeof head.event);
        event.copy(head.event,sizeof head.event-1);
        dirty=true;
    }
    template<class Engine>
    void tick(Engine &engine,double t,bool publish=false) {
        if (input_clock.enabled && !publish) return; // keep only the final committed row
        if (!dirty || (!immediate && t<due)) return;
        due=t+period;
        auto h=head;
        ++h.count;
        for (const auto &out:outputs) {
            h.layer=out.id;
            const auto tmp=out.path+".tmp";
            std::ofstream file(tmp,std::ios::binary|std::ios::trunc);
            file.write(reinterpret_cast<const char*>(&h),sizeof h);
            file.write(reinterpret_cast<const char*>(out.latest.data()),out.latest.size()*sizeof(float));
            file.close();
            if (!file || std::rename(tmp.c_str(),out.path.c_str())!=0) {
                std::remove(tmp.c_str());
                fprintf(stderr,"HID: cannot publish %s\n",out.path.c_str());
                return;
            }
        }
        dirty=false; head.count=h.count;
        const auto &latest=outputs.front().latest; // one log per snapshot
        double sum=0;
        for (float x:latest) sum+=double(x)*x;
        engine.logj("hidden","",", \"count\":"+std::to_string(h.count)+", \"pos\":"+std::to_string(h.pos)+
                    ", \"event\":\""+jesc(h.event)+"\", \"l2\":"+(std::isfinite(sum)?std::to_string(std::sqrt(sum)):"null"));
    }
    template<class Engine>
    void acknowledge(Engine &engine,const std::string &dir,int pos) {
        if (!outputs.empty()) {
            if (!dirty || head.pos!=pos || head.seq!=0 || head.time!=now_s())
                throw std::runtime_error("missing final TICK row");
            tick(engine,now_s(),true);
            if (dirty) throw std::runtime_error("TICK hidden publication failed");
        }
        const auto seconds=g39::Json(now_s()).dump();
        const auto path=dir+"/tick_done", tmp=path+".tmp";
        std::ofstream f(tmp);
        f<<seconds<<'\n';
        f.close();
        if (!f || std::rename(tmp.c_str(),path.c_str()))
            throw std::runtime_error("cannot publish tick_done");
        engine.logj("clock_tick","",", \"tick_s\":"+seconds+", \"pos\":"+std::to_string(pos)+
                    ", \"hid_count\":"+std::to_string(head.count));
    }
};
} // r40f

// r40k: share the engine's local clock and native vector boundaries with CPU tests.
static std::string g32_tz(const struct tm &lt) { char z[16]; strftime(z, sizeof z, "%z", &lt); std::string s = z; if (s.size() == 5) s.insert(3, ":"); return s; }
static std::string g32_full(time_t t) {
    static const char *WD[] = {"Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"};
    struct tm lt; localtime_r(&t, &lt); char a[32]; strftime(a, sizeof a, "%Y-%m-%d %H:%M", &lt);
    return std::string("[") + a + " " + g32_tz(lt) + " " + WD[lt.tm_wday] + "]";
}
static std::string g32_short(time_t t) { struct tm lt; localtime_r(&t, &lt); char a[16]; strftime(a, sizeof a, "[%H:%M]", &lt); return a; }
static bool g32_hm(const std::string &s) { return s.size() == 5 && isdigit((unsigned char)s[0]) && isdigit((unsigned char)s[1]) && s[2] == ':' && isdigit((unsigned char)s[3]) && isdigit((unsigned char)s[4]); }
template<class Token>
static void wrap_vec(const std::string &kind,bool wrap,Token start,Token end,
                     std::vector<Token> &body,std::vector<Token> &suffix) {
    if (kind=="glance" || (kind=="image" && wrap)) {
        body.push_back(start);
        suffix.insert(suffix.begin(),end);
    }
}
#ifndef RT40_SELFTEST // r40

// When a heard / said message body leaves the trunk it is not deleted: its cells move to a library sequence (LIBSEQ),
// zero copy (llama_memory_seq_cp only adds a sequence id to the same cells). A new heard line is scored against the
// library with the model's own attention: queries of the line's body tokens in the 13 global (NoPE) layers against the
// stored keys of every library token; pages that take far more than their share of attention mass are made visible to
// the trunk again (seq_cp back to seq 0) until the next heard line. Old positions keep their order (NoPE), and the
// sliding layers never reach that far back, so a restored page reads exactly as it did before it was evicted.
// Keys / queries come from cb_eval: the tensors that enter attention, "Kcur_rope-il" / "Qcur_rope-il" (on NoPE layers
// build_rope hands back the normed tensor, which cb then renames; the q norm already holds qk_scale_factor).
struct Capture { bool on = false, want_q = false, bad = false; std::string why; std::vector<std::vector<float>> K, Q; } g_cap;
static int global_idx(const char *name, const char *prefix) {
    size_t n = strlen(prefix); if (strncmp(name, prefix, n) != 0 || name[n] != '-') return -1;
    char *end = nullptr; long il = strtol(name + n + 1, &end, 10);
    if (end == name + n + 1 || *end != '\0') return -1;               // exact name only, not "... (view) (permuted)"
    return il % 4 == 3 ? (int)il / 4 : -1;                             // global layers 3, 7, ..., 51
}
static r40::Hidden hid; // r40f
static bool cap_cb(struct ggml_tensor *t, bool ask, void *) {
    if (auto *out=hid.wants(t->name)) { // r40n: independent of LIB
        if (!ask) hid.capture(*out,t->type==GGML_TYPE_F32 && t->nb[0]==sizeof(float) && t->ne[2]==1 && t->ne[3]==1,
                              t->ne[0],t->ne[1],t->nb[1],
                              [t](float *dst,size_t off,size_t n){ ggml_backend_tensor_get(t,dst,off,n); });
        return true;
    }
    if (ask) return g_cap.on && (global_idx(t->name, "Kcur_rope") >= 0 || (g_cap.want_q && global_idx(t->name, "Qcur_rope") >= 0));
    if (!g_cap.on) return true;
    bool isq = false; int g = global_idx(t->name, "Kcur_rope"); if (g < 0) { g = global_idx(t->name, "Qcur_rope"); isq = true; }
    if (g < 0 || (isq && !g_cap.want_q)) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) { g_cap.bad = true; g_cap.why = std::string(t->name) + " type " + std::to_string(t->type) + " contiguous " + std::to_string(ggml_is_contiguous(t)); return true; }
    auto &dst = isq ? g_cap.Q[g] : g_cap.K[g]; size_t n = ggml_nelements(t), o = dst.size();
    dst.resize(o + n); ggml_backend_tensor_get(t, dst.data() + o, 0, n * sizeof(float)); return true;   // returning false would abort the decode
}
static const int NG = 13, KV_H = 2, Q_H = 32, HD = 128;
// word characters (CJK, letters, digits) of a UTF-8 string, for the rt28 copy checks
static std::u32string word_chars(const std::string &s) {
    std::u32string o; size_t i = 0;
    while (i < s.size()) {
        unsigned char c = s[i]; int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        uint32_t cp = n == 1 ? c : c & (0xFF >> (n + 1)); for (int k = 1; k < n && i + k < s.size(); k++) cp = (cp << 6) | (s[i + k] & 0x3F);
        if ((cp < 0x80 && isalnum((int)cp)) || (cp >= 0x3400 && cp <= 0x9FFF)) o += (char32_t)cp; i += n;
    }
    return o;
}
// ---------- KV merge through the sequence state buffer ----------
// base (global-layer) cache layout for one sequence, host format:
// u32 n_stream; per stream: u32 cell_count; meta[cell_count] {i32 pos; u32 n_seq; [ext]; i32 seq[n_seq]};
// u32 v_trans; u32 n_layer; u32 n_rot_k; u32 n_rot_v; per layer {i32 k_type; u64 k_row; rows}; per layer {i32 v_type; u64 v_row; rows}
struct BaseView { uint32_t cells = 0, n_layer = 0; uint64_t k_row = 0, v_row = 0; std::vector<size_t> koff, voff; std::vector<int32_t> pos; bool ok = false; };
static BaseView parse_base_at(const std::vector<uint8_t> &b, size_t o0, int ext, int seq);
// the buffer starts with an 8-byte word before n_stream in this llama.cpp build (seen in a dump, 2026-12-25).
// review rev1225f #1/#4: strict single-sequence metadata, every layer checked, full bounds; exactly one layout must pass
static BaseView parse_base(const std::vector<uint8_t> &b, int seq = 0) {
    BaseView best; int n_ok = 0;
    for (size_t o0 : {0, 8, 16}) for (int ext : {0, 8}) { BaseView v = parse_base_at(b, o0, ext, seq); if (v.ok) { n_ok++; best = v; } }
    return n_ok == 1 ? best : BaseView{};
}
static BaseView parse_base_at(const std::vector<uint8_t> &b, size_t o0, int ext, int seq) {
    BaseView v; size_t o = o0, N = b.size();
    auto has = [&](size_t at, size_t n) { return at <= N && n <= N - at; };
    auto u32 = [&](size_t at) { uint32_t x; memcpy(&x, &b[at], 4); return x; };
    if (!has(o, 8)) return v;
    if (u32(o) != 1) return v; o += 4;                                   // n_stream
    v.cells = u32(o); o += 4; if (v.cells == 0 || v.cells > 1000000) return v;
    for (uint32_t i = 0; i < v.cells; i++) {
        if (!has(o, 8 + ext + 4)) return v;
        int32_t p; memcpy(&p, &b[o], 4); uint32_t ns = u32(o + 4); o += 8 + ext;
        if (ns != 1) return v; int32_t sq; memcpy(&sq, &b[o], 4); o += 4; if (sq != seq) return v;
        v.pos.push_back(p);
    }
    if (!has(o, 16)) return v;
    uint32_t vt = u32(o), nl = u32(o + 4); o += 16; if (vt != 0 || nl != 13) return v;
    for (uint32_t l = 0; l < nl; l++) {
        if (!has(o, 12)) return v; int32_t t; memcpy(&t, &b[o], 4); uint64_t r; memcpy(&r, &b[o + 4], 8); o += 12;
        if (t != GGML_TYPE_F16 || r != 512 || !has(o, (size_t)v.cells * r)) return v;
        v.koff.push_back(o); o += (size_t)v.cells * r;
    }
    for (uint32_t l = 0; l < nl; l++) {
        if (!has(o, 12)) return v; int32_t t; memcpy(&t, &b[o], 4); uint64_t r; memcpy(&r, &b[o + 4], 8); o += 12;
        if (t != GGML_TYPE_F16 || r != 512 || !has(o, (size_t)v.cells * r)) return v;
        v.voff.push_back(o); o += (size_t)v.cells * r;
    }
    std::vector<int32_t> sp = v.pos; std::sort(sp.begin(), sp.end());
    if (std::adjacent_find(sp.begin(), sp.end()) != sp.end()) return v;   // positions must be unique
    v.n_layer = nl; v.k_row = 512; v.v_row = 512; v.ok = true; return v;
}
// MEM: helpers copied from mem_chat.cpp
extern "C" void llama_mem_set_pos_bias(const float *bias, int n);   // patched library only (tools/llama_mem); called only with MEM and LOGC set
// K layout: the GGUF stores q/k with the RoPE pairs interleaved, the HF model half-split; keys from the PyTorch side
// process must be permuted: gguf[h][2 i + p] = hf[h][64 p + i]. KPERM=0 switches it off.
static void kperm(std::vector<uint8_t> &kv, int n) {
    if (const char *e = getenv("KPERM")) if (atoi(e) == 0) return;
    uint8_t t[512];
    for (size_t r = 0; r < (size_t)13 * n; r++) { uint8_t *row = &kv[r * 512]; memcpy(t, row, 512);
        for (int h = 0; h < 2; h++) for (int i = 0; i < 64; i++) for (int q = 0; q < 2; q++) memcpy(row + 2 * (h * 128 + 2 * i + q), t + 2 * (h * 128 + 64 * q + i), 2); }
}
static bool file_exists(const std::string &p) { std::ifstream f(p); return f.good(); }
// ---- g32 helpers end ----
// distinct character bigrams over word characters only (punctuation never forms a bigram), for the retrieval hook
static std::set<std::u32string> bigram_set(const std::string &s) {
    auto w = word_chars(s); std::set<std::u32string> B; for (size_t i = 0; i + 1 < w.size(); i++) B.insert(w.substr(i, 2)); return B;
}
static int shared_bigrams(const std::set<std::u32string> &Q, const std::string &s) { auto B = bigram_set(s); int n = 0; for (auto &g : Q) n += (int)B.count(g); return n; }
// MEM: end of helpers
// cluster rows idx (cells) of one layer into C centroids; write centroid c into carrier cell car[c]
static void merge_layer(std::vector<uint8_t> &b, size_t koff, size_t voff, uint64_t krow, uint64_t vrow,
                        const std::vector<int> &idx, const std::vector<int> &car, int C) {
    int n = idx.size(), dk = krow / 2, dv = vrow / 2;
    auto K = [&](int i, int d) { ggml_fp16_t h; memcpy(&h, &b[koff + (size_t)idx[i] * krow + 2 * d], 2); return ggml_fp16_to_fp32(h); };
    auto V = [&](int i, int d) { ggml_fp16_t h; memcpy(&h, &b[voff + (size_t)idx[i] * vrow + 2 * d], 2); return ggml_fp16_to_fp32(h); };
    std::vector<float> cen(C * dk); std::vector<int> asg(n, 0);
    for (int c = 0; c < C; c++) { int i0 = (int)((long)c * n / C); for (int d = 0; d < dk; d++) cen[c * dk + d] = K(i0, d); }
    for (int it = 0; it < 6; it++) {
        for (int i = 0; i < n; i++) { float best = 1e30f; for (int c = 0; c < C; c++) { float dd = 0; for (int d = 0; d < dk; d++) { float t = K(i, d) - cen[c * dk + d]; dd += t * t; } if (dd < best) { best = dd; asg[i] = c; } } }
        std::vector<float> sum(C * dk, 0.f); std::vector<int> cnt(C, 0);
        for (int i = 0; i < n; i++) { cnt[asg[i]]++; for (int d = 0; d < dk; d++) sum[asg[i] * dk + d] += K(i, d); }
        for (int c = 0; c < C; c++) if (cnt[c]) for (int d = 0; d < dk; d++) cen[c * dk + d] = sum[c * dk + d] / cnt[c];
    }
    std::vector<float> vs(C * dv, 0.f); std::vector<int> cnt(C, 0);
    for (int i = 0; i < n; i++) { cnt[asg[i]]++; for (int d = 0; d < dv; d++) vs[asg[i] * dv + d] += V(i, d); }
    
    // r_c proportional to its cluster size (largest remainder, every non-empty cluster gets at least one when T >= C)
    int T = car.size(); std::vector<int> r(C, 0); std::vector<double> quota(C, 0.); int used = 0, nz = 0;
    for (int c = 0; c < C; c++) if (cnt[c]) nz++;
    int lo = T >= nz ? 1 : 0;
    for (int c = 0; c < C; c++) { if (!cnt[c]) continue; quota[c] = (double)T * cnt[c] / n; r[c] = std::max(lo, (int)std::floor(quota[c])); used += r[c]; }
    while (used < T) { int bc = -1; double bg = -1e9; for (int c = 0; c < C; c++) if (cnt[c] && quota[c] - r[c] > bg) { bg = quota[c] - r[c]; bc = c; } r[bc]++; used++; }
    while (used > T) { int bc = -1; double bg = -1e9; for (int c = 0; c < C; c++) if (cnt[c] && r[c] > lo && r[c] - quota[c] > bg) { bg = r[c] - quota[c]; bc = c; } r[bc]--; used--; }
    int slot = 0;
    for (int c = 0; c < C; c++) for (int k = 0; k < r[c] && slot < T; k++, slot++) {
        for (int d = 0; d < dk; d++) { ggml_fp16_t h = ggml_fp32_to_fp16(cen[c * dk + d]); memcpy(&b[koff + (size_t)car[slot] * krow + 2 * d], &h, 2); }
        for (int d = 0; d < dv; d++) { ggml_fp16_t h = ggml_fp32_to_fp16(vs[c * dv + d] / cnt[c]); memcpy(&b[voff + (size_t)car[slot] * vrow + 2 * d], &h, 2); }
    }
}

struct Engine {
    llama_model *model = nullptr; llama_context *ctx = nullptr; const llama_vocab *vocab = nullptr;
    llama_batch batch{};
    int trunk_end = 0;                    // next free position on the trunk (seq 0)
    std::vector<llama_token> trunk_tok;   // tokens of the trunk, for bookkeeping
    struct Ev { int start, hdr_end, end; std::string kind; bool pruned = false; int live = -1; std::vector<float> surp; std::vector<std::vector<int>> groups; std::vector<int> carpos; bool gone = false; std::vector<float> score; std::string vec_path; int vec_n = 0;
        // g39m: absolute positions never move. A partial image is not a pruned text stub.
        int full_begin = 0, full_end = 0;
        bool downgraded = false;
        int span_cells() const { return end - start - (downgraded ? full_end - full_begin : 0); }
    };   // score: importance used instead of surp when set   // gone: whole message removed   // groups: kept raw positions, highest surprisal first   // surp[i] = -log p of token start+i   // live = body cells kept after pruning   // g34: vec_path / vec_n: a message whose body is vec_n embedding vectors read from that file (no token ids)
    std::vector<Ev> events;               // committed events with their position ranges
    int sys_end = 0;
    FILE *log = nullptr;

    std::vector<llama_token> tok(const std::string &s, bool special = true) {
        std::vector<llama_token> v(s.size() + 16);
        int n = llama_tokenize(vocab, s.c_str(), (int)s.size(), v.data(), (int)v.size(), false, special);
        if (n < 0) { v.resize(-n); n = llama_tokenize(vocab, s.c_str(), (int)s.size(), v.data(), (int)v.size(), false, special); }
        v.resize(n); return v;
    }
    std::string piece(llama_token t) {
        char buf[256]; int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true); return n > 0 ? std::string(buf, n) : "";
    }
    // r40f: the final layer gathers logits rows only. Always include the last
    // token there, even in a trunk batch with sparse surprisal outputs.
    int decode_batch(llama_batch &b,const std::string *event=nullptr) {
        if (event && !hid.outputs.empty()) hid.begin();
        if (hid.active) {
            if (!event) hid.begin(); // r40n: reset staged rows for each batch
            if (hid.last_layer) b.logits[b.n_tokens-1]=1;
        }
        int rc=llama_decode(ctx,b);
        if (!rc && event && hid.active) {
            const int last=b.n_tokens-1;
            hid.finish(b.seq_id[last][0],b.pos[last],*event,now_s());
            hid.tick(*this,hid.head.time);
        }
        return rc;
    }
    // decode tokens for one sequence starting at position pos. With surp: score targets [s_lo, s_hi) by -log p from the
    // previous position (review rev1225h #3: only those rows ask for logits; 64-row batches keep the host buffer ~49 MiB)
    void decode_seq(const std::vector<llama_token> &t, int seq, int pos, bool want_last, std::vector<float> *surp = nullptr, int s_lo = 0, int s_hi = 0, const std::string *event = nullptr) { // r40f
        if (surp) surp->assign(t.size(), 0.f);
        const int nv = llama_vocab_n_tokens(vocab); const size_t CH = surp ? 64 : 256;
        for (size_t i = 0; i < t.size(); i += CH) {
            batch.n_tokens = 0;
            size_t n = std::min<size_t>(CH, t.size() - i);
            for (size_t j = 0; j < n; j++) {
                int k = batch.n_tokens++; size_t tg = i + j + 1;
                batch.token[k] = t[i + j]; batch.pos[k] = pos + (int)(i + j); batch.n_seq_id[k] = 1; batch.seq_id[k][0] = seq;
                batch.logits[k] = (surp && (int)tg >= s_lo && (int)tg < s_hi) || (want_last && i + j == t.size() - 1);
            }
            // r40z: only the final chunk owns the insertion's last position.
            if (decode_batch(batch,hid.immediate && i+n<t.size()?nullptr:event) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
            if (surp) for (size_t j = 0; j < n; j++) {
                size_t tg = i + j + 1; if ((int)tg < s_lo || (int)tg >= s_hi || tg >= t.size()) continue;
                const float *lg = llama_get_logits_ith(ctx, (int)j);
                if (!lg) { fprintf(stderr, "missing surprisal logits\n"); exit(1); }
                float mx = *std::max_element(lg, lg + nv); double z = 0;
                for (int v = 0; v < nv; v++) z += std::exp((double)lg[v] - mx);
                double sc = (double)mx + std::log(z) - lg[t[tg]];
                if (!std::isfinite(sc) || sc > 1e30) { fprintf(stderr, "non-finite surprisal\n"); exit(1); }
                (*surp)[tg] = (float)sc;
            }
        }
    }
    void logj(const std::string &kind, const std::string &text, const std::string &extra = "") {
        // g33: a reader crashed on half a UTF-8 character (texts cut with substr, or a line seen half written): the text
        // g33: loses bytes that do not form whole characters, and the event goes out as one complete line in one write()
        const std::string ln = g39::event_line(kind,utf8_clean(text),utf8_clean(extra));
        fflush(log); if (write(fileno(log), ln.data(), ln.size()) < 0) fprintf(stderr, "events.jsonl: write failed\n");   // g33: the file is opened "a", so one write() is one whole appended line
        printf("[%7.1fs] %s: %s\n", now_s(), kind.c_str(), text.c_str()); fflush(stdout);
    }
    // append a full message to the trunk
    // g34 (PERCEPT): with vec, the body is the text (a stamp / prefix) followed by vn vectors in the input-embedding space,
    // g34: fed as they are; they take vn ordinary positions and a placeholder id in the bookkeeping. Same path as text
    // g34: otherwise. Returns false (trunk unchanged) only when the vectors cannot be decoded.
    bool decode_embd(const float *v, int n, int seq, int pos) {   // g34: E.batch holds token ids only: vectors go in their own embd batch
        const int D = llama_model_n_embd(model); llama_batch vb = llama_batch_init(std::min(n, 256), D, 1); bool ok = true;   // g34
        for (int i = 0; ok && i < n; i += 256) {   // g34
            const int m = std::min(256, n - i); vb.n_tokens = m; memcpy(vb.embd, v + (size_t)i * D, (size_t)m * D * sizeof(float));   // g34
            for (int j = 0; j < m; j++) { vb.pos[j] = pos + i + j; vb.n_seq_id[j] = 1; vb.seq_id[j][0] = seq; vb.logits[j] = 0; }   // g34
            ok = decode_batch(vb) == 0;   // r40f
        }   // g34
        llama_batch_free(vb); return ok;   // g34
    }   // g34
    bool commit(const std::string &header, const std::string &body, const std::string &kind, const std::vector<float> *vec = nullptr, int vn = 0, const std::string &vpath = std::string(), llama_token vph = 0, const std::string &ending = "<|eot|>", int low_n = 0) {   // g39m
        auto h = tok(header), b = tok(body, kind=="tool_call"), e = tok(ending); // g39
        if (vec) wrap_vec(kind,percept_wrap,image_start,image_end,b,e); // r40k
        if (vec) b.insert(b.end(), vn, vph);   // g34
        std::vector<llama_token> all = h; all.insert(all.end(), b.begin(), b.end()); all.insert(all.end(), e.begin(), e.end());
        int lo = (int)h.size() + KEEP, hi = (int)(h.size() + b.size());
        if (vec && !hid.outputs.empty()) hid.begin(); // r40f: stage until commit succeeds, including vector suffix
        if (LIB) { g_cap.on = true; g_cap.want_q = kind == "heard"; g_cap.bad = false; g_cap.K.assign(NG, {}); g_cap.Q.assign(NG, {}); }
        if (vec) {   // g34: text part as tokens, the vectors, then <|eot|>; no surprisal for vectors
            const std::vector<llama_token> pre(all.begin(), all.end() - e.size() - vn); decode_seq(pre, 0, trunk_end, false);   // g34
            if (!decode_embd(vec->data(), vn, 0, trunk_end + (int)pre.size())) { llama_memory_seq_rm(llama_get_memory(ctx), 0, trunk_end, -1); g_cap.on = false; hid.active=false; return false; }   // r40f: what was decoded is removed again
            decode_seq(e, 0, trunk_end + (int)pre.size() + vn, false);   // g34
        }   // g34
        std::vector<float> sp; if (!vec) decode_seq(all, 0, trunk_end, false, (KEEPF > 0 && hi - lo > CENT) ? &sp : nullptr, lo, hi, &kind);   // r40f
        if (hid.active) { // r40f
            hid.finish(0,trunk_end+(int)all.size()-1,kind,now_s());
            hid.tick(*this,now_s());
        }
        events.push_back({trunk_end, trunk_end + (int)h.size(), trunk_end + (int)all.size(), kind}); events.back().surp = sp;
        if (vec) { events.back().vec_path = vpath; events.back().vec_n = vn; }   // g34
        if (low_n) { // g39m: hi is just past the last vector, independent of the suffix length.
            auto &ev = events.back();
            ev.full_end = trunk_end + hi;
            ev.full_begin = ev.full_end - (vn - low_n);
        }
        if (kind == "heard") heard_turns++;
        heard_idx_of_ev.push_back(kind == "heard" ? heard_turns : -1);
        if (LIB) { g_cap.on = false; store_capture((int)events.size() - 1, (int)all.size(), (int)h.size(), (int)b.size(), kind == "heard"); }
        
        // person has not said before gets +100; when the other person later uses one of its words it gets +50 per use
        if (NOVEL && !sp.empty()) {
            Ev &ev = events.back();
            if (kind == "said" || kind == "said_cut") {
                ev.score = sp;
                for (int q = ev.hdr_end - ev.start; q < ev.end - ev.start - 1; q++) {
                    llama_token t = all[q]; if (!is_punct(t) && !heard_count.count(t)) ev.score[q] += 100.f;
                }
            }
        }
        if (NOVEL && kind == "heard") {
            std::map<llama_token, int> here; for (auto t : b) if (!is_punct(t)) here[t]++;
            for (auto &ev : events) {
                if (ev.gone || ev.score.empty() || (ev.kind != "said" && ev.kind != "said_cut")) continue;
                for (int q = ev.hdr_end - ev.start; q < ev.end - ev.start - 1; q++) if (here.count(trunk_tok[ev.start + q])) ev.score[q] += 50.f;
            }
            for (auto &kv : here) heard_count[kv.first] += kv.second;
        }
        trunk_end += (int)all.size(); trunk_tok.insert(trunk_tok.end(), all.begin(), all.end());
        return true;   // g34
    }
    // g36 (CLAUSE): take back the newest message so it can be committed again one clause longer. Only when it is the
    // g36: last event, untouched by memory (not pruned / gone, not a library page, no vectors); else false, nothing changed
    bool uncommit_last(int ei) {   // g36
        if (ei < 0 || ei != (int)events.size() - 1) return false;   // g36
        const Ev &e = events[ei]; if (e.pruned || e.gone || e.end != trunk_end || page_of_ev.count(ei) || e.vec_n > 0) return false;   // g36
        if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, e.start, -1)) return false;   // g36: seq 0 only; branches keep their own copies until re-placed
        trunk_end = e.start; trunk_tok.resize(e.start); evK.erase(ei); events.pop_back(); heard_idx_of_ev.pop_back();   // g36: said is never "heard", so heard_turns / heard_count are untouched
        return true;   // g36
    }   // g36
    int live_tokens() { int n = sys_end + marker_len; for (auto &e : events) n += e.gone ? 0 : e.pruned ? (e.hdr_end - e.start + (e.live >= 0 ? e.live : std::min(KEEP + CENT_LIVE, e.end - e.hdr_end)) + 1) : e.span_cells(); return n; } // g39m
    // g39k BEGIN tier
    bool percept_wrap = false, percept_tier = false;
    llama_token image_start = -1, image_end = -1;
    double full_s = 30, share = 0.2;
    bool percept_config(bool ticks) {
        percept_wrap = getenv("PERCEPT_WRAP") && atoi(getenv("PERCEPT_WRAP")) == 1;
        percept_tier = getenv("PERCEPT_TIER") && atoi(getenv("PERCEPT_TIER")) == 1;
        if (percept_wrap || ticks) { // r40k: glance always uses native boundaries
            auto a = tok("<|image_start|>"), b = tok("<|image_end|>");
            if (a.size()==1 && b.size()==1 && a[0]!=b[0] &&
                piece(a[0])=="<|image_start|>" && piece(b[0])=="<|image_end|>") {
                image_start=a[0]; image_end=b[0];
            } else if (percept_wrap) return false; // r40k: otherwise reject only glance
        }
        if (!percept_tier) return true;
        auto read = [](const char *key, double &v) {
            const char *s = getenv(key); if (!s) return true;
            char *end; v = strtod(s, &end);
            return end != s && !*end && std::isfinite(v) && v >= 0;
        };
        return read("PERCEPT_FULL_S", full_s) && read("PERCEPT_SHARE", share) && share <= 1;
    }
    struct Low { std::string path; int n = 0; std::vector<float> v; };
    // g39m: one entry per original message, ordered by arrival. No vector replay.
    struct Sight { double born; std::string stamp; };
    std::map<int, Sight> sights;
    void tier_log(const std::string &action, int i) {
        const auto &e = events[i];
        const auto it = sights.find(i);
        const bool partial = action == "downgrade";
        const int a = partial ? e.full_begin : e.start, b = partial ? e.full_end : e.end;
        logj("percept_tier", action, ", \"stamp\": \"" + jesc(it == sights.end() ? "" : it->second.stamp) +
             "\", \"start\": " + std::to_string(a) + ", \"end\": " + std::to_string(b) +
             ", \"n_tokens\": " + std::to_string(partial ? b-a : e.span_cells()) +
             ", \"vec\": \"" + jesc(e.vec_path) + "\"");
    }
    bool remove_sight(Ev &e) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, e.start, e.end)) {
            logj("percept_error", "seq_rm failed for the old image at " + std::to_string(e.start));
            return false;
        }
        e.gone = e.pruned = true; e.live = 0;
        return true;
    }
    bool maintain_sights(double now, int keep) { // g39m
        bool changed = false;
        int legacy = 0, used = 0;
        for (const auto &[i, sight] : sights) {
            auto &e = events[i];
            if (e.gone) continue;
            if (!e.full_end) ++legacy;
            else if (!e.downgraded && now - sight.born >= full_s) {
                if (llama_memory_seq_rm(llama_get_memory(ctx), 0, e.full_begin, e.full_end)) {
                    e.downgraded = changed = true;
                    tier_log("downgrade", i);
                } else logj("percept_error", "seq_rm failed for K16 at " + std::to_string(e.full_begin));
            }
            used += e.span_cells();
        }
        const int limit = int(share * (MEM ? double(SEG)+RECENT : BUDGET));
        auto drop = [&](int i, const char *reason) {
            auto &e = events[i];
            if (!remove_sight(e)) return;
            used -= e.span_cells();
            tier_log(reason, i);
            changed = true;
        };
        for (const auto &[i, sight] : sights)
            if (!events[i].gone && !events[i].full_end && legacy-- > keep) drop(i, "drop_keep");
        // g39m: oldest remaining K2 messages first, then full frames if still over budget.
        for (bool low : {true, false}) for (const auto &[i, sight] : sights) {
            if (used <= limit) break;
            if (!events[i].gone && low == events[i].downgraded)
                drop(i, low ? "drop_low" : "drop_full");
        }
        for (auto it = sights.begin(); it != sights.end(); )
            if (events[it->first].gone) it = sights.erase(it); else ++it;
        return changed;
    }
    // g39k END tier
    // g34 (PERCEPT): keep only the newest `keep` sight messages (kind "image": IMG and VEC sight together); an older one
    // g34: goes whole (header too) by a plain seq_rm of its span, exactly as prune() drops a whole message (level 3):
    // g34: nothing after it is decoded again
    void percept_evict(int keep) {   // g34
        int seen = 0; // g39k
        for (int i = (int)events.size() - 1; i >= 0; i--) {   // g34
            Ev &e = events[i]; if (e.kind != "image" || e.gone || ++seen <= keep) continue;   // g34
            if (!remove_sight(e)) continue; // g39k
            logj("percept_dropped", "positions " + std::to_string(e.start) + "-" + std::to_string(e.end), ", \"n_tokens\": " + std::to_string(e.end - e.start));   // g34
        }   // g34
    }   // g34
    double MASSF = 0;                     // carriers per merged event = max(CENT, round(body * MASSF)); 0 = just CENT
    double KEEPF = 0; int NB = 1;          // keep the top KEEPF of body tokens by surprisal as raw KV, each with NB neighbours
    
    std::vector<char> keep_mask(const Ev &e, std::vector<std::vector<int>> *groups = nullptr) {
        int a = e.hdr_end + KEEP, n = std::max(0, e.end - 1 - a); std::vector<char> m(n, 0);
        if (KEEPF <= 0 || n <= 0 || (int)e.surp.size() != e.end - e.start) return m;
        int quota = std::max(1, (int)std::lround(n * KEEPF)), used = 0; std::vector<int> ord(n); for (int i = 0; i < n; i++) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { const auto &S = e.score.empty() ? e.surp : e.score; return S[a - e.start + x] > S[a - e.start + y]; });
        for (int i = 0; i < n && used < quota; i++) {
            if (m[ord[i]]) continue;
            if (SKIP_PUNCT && is_punct(trunk_tok[a + ord[i]])) continue;
            std::vector<int> g; for (int d = -NB; d <= NB; d++) { int q = ord[i] + d; if (q >= 0 && q < n && !m[q]) g.push_back(q); }
            if (used + (int)g.size() > quota) { g = {ord[i]}; }          // not enough room for the neighbours: the seed alone
            for (int q : g) m[q] = 1; used += g.size();
            if (groups) { std::vector<int> gp; for (int q : g) gp.push_back(a + q); groups->push_back(gp); }
        }
        return m;
    }
    struct Plan { Ev *e; std::vector<char> mask; std::vector<std::vector<int>> groups; int nk, T; int mode; };   // mode 0 compress, 1 halve, 2 evict
    Plan make_plan(Ev &e) {
        Plan p{&e, {}, {}, 0, 0, 0}; p.mask = keep_mask(e, &p.groups); for (char x : p.mask) p.nk += x;
        int R = (int)p.mask.size() - p.nk; p.T = CENT == 0 ? 0 : R > CENT ? std::max(CENT, (int)std::lround(R * MASSF)) : R; return p;   
    }
    int nraw(const Ev &e) { int c = 0; for (auto &g : e.groups) c += g.size(); return c; }
    bool pruned_now = false; int kept_log = 0;
    
    // earlier conversation is incomplete. It carries no facts; it only tells the model the past has holes, so that it can
    
    bool forgot_now = false, marker_done = false; int marker_len = 0;
    std::string MARKER = "<|start|>system<|message|><prompt_text prompt, not included><|eot|>";
    void place_marker() {
        if (marker_done) return;
        int first = trunk_end; for (auto &e : events) if (!e.gone) { first = e.start; break; }
        auto mt = tok(MARKER);
        if (first - sys_end < (int)mt.size()) return;                  // gap not wide enough yet; try after the next deletion
        // llama.cpp needs each sequence's new tokens to continue its last position (chatrt36 died here at turn ~250),
        // so the marker is decoded on a scratch sequence that holds only the system prompt, then its cells are shared
        // into the trunk
        auto mem = llama_get_memory(ctx);
        llama_memory_seq_rm(mem, 3, -1, -1);
        llama_memory_seq_cp(mem, 0, 3, 0, sys_end);
        decode_seq(mt, 3, sys_end, false);                              // sees only the system prompt
        llama_memory_seq_cp(mem, 3, 0, sys_end, sys_end + (int)mt.size());
        llama_memory_seq_rm(mem, 3, -1, -1);
        marker_len = (int)mt.size(); marker_done = true; logj("memory_marker", "placed " + std::to_string(marker_len) + " tokens at " + std::to_string(sys_end));
    } bool DROP_THOUGHTS = false; bool SKIP_PUNCT = false; bool NOVEL = false; std::map<llama_token, int> heard_count;
    std::map<std::string, int> kept_log_kind;
    bool is_punct(llama_token t) {               // the piece has no letter, digit or CJK character
        std::string p = piece(t); size_t i = 0;
        while (i < p.size()) {
            unsigned char c = p[i];
            if (c < 0x80) { if (isalnum(c)) return false; i++; continue; }
            int n = (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
            if (n == 3 && i + 2 < p.size()) {
                unsigned cp = ((c & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
                if (cp >= 0x3400 && cp <= 0x9FFF) return false;            // CJK ideographs
            }
            if (n == 4) return false;
            i += n;
        }
        return true;
    }
    int CENT_LIVE = 3;
    int BUDGET = 6000, KEEP = 4, RECENT = 2048;   
    int CENT = 3;
    static std::string utf8_clean(const std::string &s) {   // drop bytes that do not form complete UTF-8 characters
        std::string o; size_t i = 0;
        while (i < s.size()) {
            unsigned char c = s[i]; int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
            bool ok = n > 0 && i + n <= s.size(); for (int k = 1; ok && k < n; k++) ok = ((unsigned char)s[i + k] >> 6) == 2;
            if (ok) { o.append(s, i, n); i += n; } else i++;
        }
        return o;
    }
    static bool is_thought(const std::string &k) { return k == "thought" || k == "note"; }
    // ---- page library (duo_rt24) ----
    bool LIB = false; int LIBSEQ = 4, LIB_CAP = 40000, LIB_RESTORE = 1024, LIB_PAGES = 4, LIB_NB = 1; double LIB_MIN = 2.0;
    
    // with its LIB_NB nearest library neighbours on each side in time (event order), as EM-LLM's contiguity buffer
    struct Page { int ev; std::vector<std::pair<int,int>> ranges; bool restored = false; int ntok = 0; int recalls = 0, last_turn = 0, level = 0; std::set<int> gone; };   // rt30: gone = positions shrink() deleted (review #31)
    
    // the memory recalled least (then least recently, in heard turns) loses half of its body tokens - punctuation first,
    // then filler words, digits and content words last; after LIB_LEVELS halvings it goes whole. Being recalled counts
    // as use. The kept tokens' KV still carry what the dropped ones said (shift_test 12-25), so a thinned memory is fuzzy.
    int heard_turns = 0, LIB_LEVELS = 3; double LIB_C = 8.0;
    std::vector<int> heard_idx_of_ev;   // rt28: heard-turn number of each event (-1 for other kinds), for the trunk_window log
    int oldest_whole_heard() { for (size_t i = 0; i < events.size(); i++) if (events[i].kind == "heard" && !events[i].pruned && !events[i].gone) return heard_idx_of_ev[i]; return heard_turns; }
    std::vector<Page> pages; std::map<int, int> page_of_ev;
    std::map<int, std::vector<float>> evK;     // event index -> keys, [token][global layer][kv head][128]
    std::vector<float> lastQ;                  // last heard body: [token][global layer][kv head][128], mean of each 16-head group
    struct LibAdd { Ev *e; int lo, hi; bool whole; }; std::vector<LibAdd> lib_pend;
    void store_capture(int ei, int n, int nh, int nb, bool heard) {
        const size_t KR = KV_H * HD, QR = Q_H * HD;
        bool ok = !g_cap.bad; for (int g = 0; g < NG && ok; g++) ok = g_cap.K[g].size() == (size_t)n * KR && (!heard || g_cap.Q[g].size() == (size_t)n * QR);
        if (!ok) { logj("memory_error", "key capture incomplete for event " + std::to_string(ei) + ": n=" + std::to_string(n) + " K0=" + std::to_string(g_cap.K[0].size() / KR) +
                         " Q0=" + std::to_string(g_cap.Q[0].size() / QR) + " " + g_cap.why); return; }
        std::vector<float> k((size_t)n * NG * KR);
        for (int i = 0; i < n; i++) for (int g = 0; g < NG; g++) memcpy(&k[((size_t)i * NG + g) * KR], &g_cap.K[g][(size_t)i * KR], KR * sizeof(float));
        evK[ei] = std::move(k);
        if (heard) {
            lastQ.assign((size_t)nb * NG * KR, 0.f);
            for (int i = 0; i < nb; i++) for (int g = 0; g < NG; g++) for (int h = 0; h < Q_H; h++)
                for (int d = 0; d < HD; d++) lastQ[(((size_t)i * NG + g) * KV_H + h / (Q_H / KV_H)) * HD + d] += g_cap.Q[g][(size_t)(nh + i) * QR + h * HD + d] / (Q_H / KV_H);
        }
    }
    // r40: private thoughts stay out of the long-term library.
    void lib_add(Ev *e, int lo, int hi, bool whole) { if (LIB && e->kind != "thought" && hi > lo) lib_pend.push_back({e, lo, hi, whole}); }
    void lib_commit() {
        auto mem = llama_get_memory(ctx);
        for (auto &la : lib_pend) {
            int ei = (int)(la.e - events.data()); auto it = page_of_ev.find(ei);
            if (it == page_of_ev.end()) { pages.push_back({ei, {}}); pages.back().last_turn = heard_turns; it = page_of_ev.emplace(ei, (int)pages.size() - 1).first; }
            Page &pg = pages[it->second];
            if (la.whole) {   // rt30: a whole commit after an earlier halving must skip the tokens shrink() already deleted
                pg.ranges.clear();
                for (int q = la.e->start; q < la.e->end; q++) { if (pg.gone.count(q)) continue; if (!pg.ranges.empty() && pg.ranges.back().second == q) pg.ranges.back().second++; else pg.ranges.push_back({q, q + 1}); }
            } else pg.ranges.push_back({la.lo, la.hi});
            pg.ntok = 0; for (auto &r : pg.ranges) pg.ntok += r.second - r.first;
        }
        lib_pend.clear();
        int total = 0; for (auto &pg : pages) total += pg.ev >= 0 ? pg.ntok : 0;
        int shrunk = 0, dropped = 0;
        while (total > LIB_CAP) {
            int v = -1;
            for (size_t pi = 0; pi < pages.size(); pi++) {
                const Page &pg = pages[pi]; if (pg.ev < 0 || pg.ntok == 0) continue;
                if (v < 0 || std::make_pair(pg.recalls, pg.last_turn) < std::make_pair(pages[v].recalls, pages[v].last_turn)) v = (int)pi;
            }
            if (v < 0) break;
            total -= shrink(v, shrunk, dropped);
        }
        if (shrunk || dropped) logj("memory_shrink", std::to_string(shrunk) + " memories thinned, " + std::to_string(dropped) + " forgotten whole; memory now " + std::to_string(total) + " tokens");
        for (auto it = evK.begin(); it != evK.end();) {                    // keys of thoughts and of fully gone non-library events are not needed
            const Ev &e = events[it->first]; bool lib = page_of_ev.count(it->first);
            if (!lib && (e.gone || (is_thought(e.kind) && e.pruned))) it = evK.erase(it); else ++it;
        }
    }
    // halve one memory's body (or forget it whole at the last level); returns the number of tokens freed
    int shrink(int pi, int &shrunk, int &dropped) {
        static const std::set<std::string> STOP = {"a","an","the","and","or","of","to","at","in","on","for","by","as","is","are","was","were","be","it","this","that","I","you","we","they","so","then","just","also"};
        auto mem = llama_get_memory(ctx); Page &pg = pages[pi]; const Ev &e = events[pg.ev];
        std::vector<int> body;   // header tokens and the end token stay; only body tokens can go
        for (auto &r : pg.ranges) for (int q = r.first; q < r.second; q++) if (q >= e.hdr_end && q < e.end - 1) body.push_back(q);
        int before = pg.ntok;
        if (pg.level >= LIB_LEVELS || (int)body.size() <= 4) {
            for (auto &r : pg.ranges) { llama_memory_seq_rm(mem, LIBSEQ, r.first, r.second); if (pg.restored) llama_memory_seq_rm(mem, 0, r.first, r.second); }
            evK.erase(pg.ev); page_of_ev.erase(pg.ev); pg.ev = -1; pg.restored = false; pg.ranges.clear(); pg.ntok = 0; dropped++; return before;
        }
        auto prio = [&](int q) { std::string pc = piece(trunk_tok[q]); if (is_punct(trunk_tok[q])) return 0;
            for (char c : pc) if (c >= '0' && c <= '9') return 3;
            std::string t = pc; while (!t.empty() && t[0] == ' ') t.erase(0, 1); return STOP.count(t) ? 1 : 2; };
        std::vector<int> ord = body; std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { int pa = prio(a), pb = prio(b); return pa != pb ? pa < pb : a > b; });
        std::set<int> drop(ord.begin(), ord.begin() + body.size() / 2);
        for (int q : drop) { llama_memory_seq_rm(mem, LIBSEQ, q, q + 1); if (pg.restored) llama_memory_seq_rm(mem, 0, q, q + 1); pg.gone.insert(q); }
        std::vector<std::pair<int,int>> nr;   // rebuild the ranges from what is left
        for (auto &r : pg.ranges) for (int q = r.first; q < r.second; q++) { if (drop.count(q)) continue; if (!nr.empty() && nr.back().second == q) nr.back().second++; else nr.push_back({q, q + 1}); }
        pg.ranges = nr; pg.ntok = 0; for (auto &r : nr) pg.ntok += r.second - r.first; pg.level++; shrunk++;
        return before - pg.ntok;
    }
    int content_tokens(const Page &pg) { const Ev &e = events[pg.ev]; int n = 0;
        for (auto &r : pg.ranges) for (int q = r.first; q < r.second; q++) if (q >= e.hdr_end && q < e.end - 1 && !is_punct(trunk_tok[q])) n++; return n; }
    int restored_tokens() { int n = 0; for (auto &pg : pages) if (pg.restored) n += pg.ntok; return n; }
    void restore(int pi) { auto mem = llama_get_memory(ctx); Page &pg = pages[pi]; if (pg.ev < 0) return; for (auto &r : pg.ranges) llama_memory_seq_cp(mem, LIBSEQ, 0, r.first, r.second); pg.restored = true; }
    std::vector<int> unrestore_all() {
        auto mem = llama_get_memory(ctx); std::vector<int> was;
        for (size_t pi = 0; pi < pages.size(); pi++) if (pages[pi].restored) { for (auto &r : pages[pi].ranges) llama_memory_seq_rm(mem, 0, r.first, r.second); pages[pi].restored = false; was.push_back((int)pi); }
        return was;
    }
    std::string page_text(const Page &pg) { std::string t; for (auto &r : pg.ranges) for (int q = r.first; q < r.second; q++) t += piece(trunk_tok[q]); return utf8_clean(t); }
    // score every library page against the last heard line; restore the ones with far more than their share of attention
    void lib_select() {
        unrestore_all(); if (!LIB || lastQ.empty()) return;
        double t0 = now_s(); const size_t KR = KV_H * HD;
        std::vector<const float *> key; std::vector<int> src;       // one entry per library token
        for (size_t pi = 0; pi < pages.size(); pi++) {
            const Page &pg = pages[pi]; if (pg.ev < 0) continue; auto it = evK.find(pg.ev); if (it == evK.end()) continue;
            const Ev &e = events[pg.ev];
            for (auto &r : pg.ranges) for (int q = r.first; q < r.second; q++) { key.push_back(&it->second[(size_t)(q - e.start) * NG * KR]); src.push_back((int)pi); }
        }
        const int L = (int)key.size(), nq = (int)(lastQ.size() / (NG * KR)); if (L == 0 || nq == 0) return;
        const float sc = 1.0f / std::sqrt((float)HD);
        // per (global layer, kv head): for each query token a softmax over all library tokens; a page's mass is the max over
        // query tokens of the mass on its tokens; the page score is the mean of that over the 26 (layer, head) pairs
        std::vector<std::vector<double>> part(NG * KV_H, std::vector<double>(pages.size(), 0.));
        auto job = [&](int j) {
            int g = j / KV_H, h = j % KV_H; std::vector<double> lg(L), best(pages.size(), 0.), m(pages.size());
            for (int qi = 0; qi < nq; qi++) {
                const float *qv = &lastQ[(((size_t)qi * NG + g) * KV_H + h) * HD]; double mx = -1e30;
                for (int t = 0; t < L; t++) { const float *kv = key[t] + ((size_t)g * KV_H + h) * HD; float d = 0; for (int x = 0; x < HD; x++) d += qv[x] * kv[x]; lg[t] = d * sc; mx = std::max(mx, lg[t]); }
                double z = 0; for (int t = 0; t < L; t++) { lg[t] = std::exp(lg[t] - mx); z += lg[t]; }
                std::fill(m.begin(), m.end(), 0.); for (int t = 0; t < L; t++) m[src[t]] += lg[t] / z;
                for (size_t pi = 0; pi < pages.size(); pi++) best[pi] = std::max(best[pi], m[pi]);
            }
            part[j] = best;
        };
        std::vector<std::thread> th; for (int j = 0; j < NG * KV_H; j++) { th.emplace_back(job, j); if (th.size() == 8) { for (auto &x : th) x.join(); th.clear(); } }
        for (auto &x : th) x.join();
        std::vector<std::pair<double,int>> rank;
        for (size_t pi = 0; pi < pages.size(); pi++) {
            if (pages[pi].ev < 0 || pages[pi].ntok == 0) continue; double s = 0; for (auto &pp : part) s += pp[pi]; s /= part.size();
            rank.push_back({s * L / ((double)pages[pi].ntok + LIB_C), (int)pi});   // share of attention over its length, smoothed by LIB_C
            
        }
        std::sort(rank.rbegin(), rank.rend());
        int used = 0, n = 0, nb = 0; std::string out;
        for (auto &rp : rank) {
            if (rp.first < LIB_MIN || n >= LIB_PAGES) break;
            const Page &pg = pages[rp.second]; if (pg.restored || used + pg.ntok > LIB_RESTORE) continue;
            restore(rp.second); used += pg.ntok; n++; pages[rp.second].recalls++; pages[rp.second].last_turn = heard_turns;   // rt26: being recalled is use
            char b[64]; snprintf(b, sizeof b, "%.1f", rp.first); out += std::string(n > 1 ? " | " : "") + "x" + b + " " + page_text(pg).substr(0, 120);
            // neighbours in time: the nearest library pages before and after this event
            auto it = page_of_ev.find(pg.ev);
            auto lo = it, hi = it;
            for (int k = 0; k < LIB_NB; k++) {
                if (lo != page_of_ev.begin()) { --lo; Page &q = pages[lo->second]; if (!q.restored && q.ev >= 0 && used + q.ntok <= LIB_RESTORE) { restore(lo->second); used += q.ntok; nb++; out += " [prev:" + page_text(q).substr(0, 60) + "]"; } }
                if (hi != page_of_ev.end()) { ++hi; if (hi != page_of_ev.end()) { Page &q = pages[hi->second]; if (!q.restored && q.ev >= 0 && used + q.ntok <= LIB_RESTORE) { restore(hi->second); used += q.ntok; nb++; out += " [next:" + page_text(q).substr(0, 60) + "]"; } } }
            }
        }
        char tb[96]; snprintf(tb, sizeof tb, " (library %d tokens in %zu pages, %.0f ms)", L, rank.size(), 1000 * (now_s() - t0));
        logj("lib_restore", std::to_string(n) + " pages + " + std::to_string(nb) + " neighbours, " + std::to_string(used) + " tokens" + tb + (out.empty() ? "" : ": " + out));
    }
    // memory: thin out the oldest events' bodies when the trunk gets long.
    // Level 1: keep high-surprisal tokens raw, merge the rest into CENT centres (repeated T times). Level 2 (when level 1
    // cannot reach the budget): oldest already-compressed events lose everything after KEEP, in the same kind order.
    // r40s: unified KV also holds the pending input (prune runs after commit),
    // branch tail and scratch. Keep the old allocation for smaller budgets.
    uint32_t context_cells() const {
        uint32_t base = MEM ? 32768u : std::max(32768u, uint32_t(BUDGET) + 4096u);
        return base + (LIB ? (uint32_t(std::max(0,LIB_CAP)) + 4095u) / 4096u * 4096u : 0u);
    }
    // r40s: mixed beats have two tick_frame events. Retire visual-only
    // frames together, never strip the role/EOT around surviving speech.
    // Mode 4 uses the normal transactional seq_rm path without paging to LIB.
    void prune_ticks(int &est, std::vector<Plan> &sel) {
        const int cutoff = trunk_end - RECENT;
        auto discard = [&](Ev &e) {
            if (e.gone) return;
            est -= e.span_cells(); // K16 may already be absent
            sel.push_back(Plan{&e, {}, {}, 0, 0, 4});
        };
        for (size_t i = 0; i < events.size() && est > BUDGET; ++i) {
            Ev &e = events[i];
            if (e.end > cutoff) break;
            if (e.gone) continue;
            if (e.kind == "tick" || e.kind == "glance") discard(e);
            if (e.kind != "tick_frame") continue;
            size_t j = i + 1;
            bool speech = false;
            for (; j < events.size() && events[j].kind != "tick_frame"; ++j)
                if (!events[j].gone && events[j].kind != "image" && events[j].kind != "glance")
                    speech = true;
            // assemble_tick also calls prune immediately after opening a frame.
            if (j == events.size() || events[j].end > cutoff) break;
            for (size_t k = i; k <= j; ++k)
                if (!speech || events[k].kind == "glance") discard(events[k]);
            i = j;
        }
    }
    void prune() {
        if (MEM) return;   // MEM: old text is handled by mem_handover() / mem_poll(), called once per loop iteration
        auto mem = llama_get_memory(ctx);
        std::vector<Plan> sel; int est = live_tokens();
        
        // so the memory budget is spent on what it heard and said. Done every prune, whatever the budget.
        if (DROP_THOUGHTS)
            for (auto &e : events)
                if (expired_thought(e.kind,e.gone,e.end,trunk_end,RECENT)) {
                    int cur = e.pruned ? (e.hdr_end - e.start + e.live + 1) : (e.end - e.start);
                    est -= cur; sel.push_back(Plan{&e, {}, {}, 0, 0, 3});
                }
        if (est > BUDGET) prune_ticks(est, sel); // r40s
        for (const char *kind : {"thought", "note", "said", "said_cut", "heard", "tool_call", "tool_progress", "tool_result", "said_bc" /* r40 */})
            for (auto &e : events) {
                if (est <= BUDGET) break;
                if (e.pruned || e.gone || e.kind != kind || e.end > trunk_end - RECENT || (DROP_THOUGHTS && is_thought(e.kind))) continue;
                Plan p = make_plan(e); int gain = (int)p.mask.size() - p.nk - p.T;
                if (gain > 0) { est -= gain; sel.push_back(std::move(p)); }
            }
        
        // carriers; an event is deleted down to KEEP only once it has no raw tokens and at most one carrier left
        std::vector<char> chosen(events.size(), 0);
        // one blur step per event per prune (review rev1225i #1: extra passes could not free anything)
            for (size_t ei = 0; ei < events.size() && est > BUDGET; ei++) {
                Ev &e = events[ei];
                if (!e.pruned || e.gone || e.live <= KEEP || chosen[ei] || e.end > trunk_end - RECENT) continue;
                int r = nraw(e), T = (int)e.carpos.size();
                if (r == 0 && T <= 1) { est -= e.live - KEEP; sel.push_back(Plan{&e, {}, {}, 0, 0, 2}); chosen[ei] = 1; continue; }
                int keep_r = 0; std::vector<std::vector<int>> g2;
                if (!e.score.empty()) {                            // NOVEL: groups its words were used in since compression move up
                    auto gs = [&](const std::vector<int> &g) { float m = -1e30f; for (int q : g) m = std::max(m, e.score[q - e.start]); return m; };
                    std::stable_sort(e.groups.begin(), e.groups.end(), [&](const std::vector<int> &x, const std::vector<int> &y) { return gs(x) > gs(y); });
                }
                int ng = (int)e.groups.size() / 2;                // rev1225i #3: halve by groups, the top groups stay whole
                for (int gi = 0; gi < ng; gi++) { g2.push_back(e.groups[gi]); keep_r += e.groups[gi].size(); }
                int T2 = T > 1 ? std::max(1, T / 2) : T;
                est -= (r - keep_r) + (T - T2); sel.push_back(Plan{&e, {}, g2, keep_r, T2, 1}); chosen[ei] = 1;
            }
        // level 3: each deleted message still holds header + KEEP + end token (~10 cells), so over a long run the stubs
        // alone outgrow the budget (chatrt31: +373 at turn 252). Oldest stubs then go whole: its words first, then heard.
        // (duo_rt15: strict age order, so the gap opens right after the system prompt, where the marker goes)
        for (size_t ei = 0; ei < events.size() && est > BUDGET; ei++) {
            Ev &e = events[ei];
            if (e.gone || !e.pruned || e.live > KEEP || chosen[ei] || is_thought(e.kind) || e.end > trunk_end - RECENT) continue;
            est -= e.hdr_end - e.start + e.live + 1; sel.push_back(Plan{&e, {}, {}, 0, 0, 3}); chosen[ei] = 1; forgot_now = true;
        }
        if (sel.empty()) { if (live_tokens() > BUDGET) logj("memory_over_budget", std::to_string(live_tokens() - BUDGET)); return; }
        // the sequence state is read only when some event is really merged (plain deletes need only seq_rm)
        bool need_state = false; for (auto &p : sel) if (p.mode == 0 && !(p.T == 0 && p.nk == 0)) need_state = true;
        size_t sz = 0; std::vector<uint8_t> buf, orig; BaseView bv;
        if (need_state) {
            sz = llama_state_seq_get_size(ctx, 0); buf.resize(sz);
            if (sz == 0) { logj("memory_error", "empty KV state"); return; }
            if (llama_state_seq_get_data(ctx, buf.data(), sz, 0) != sz) { logj("memory_error", "get_data"); return; }
            bv = parse_base(buf, 0);
            if (!bv.ok) { logj("memory_error", "unsupported KV layout; nothing pruned"); return; }
            orig = buf;
        }
        std::vector<std::pair<int,int>> drop;                // position ranges to delete after the write-back
        std::vector<std::pair<Ev*,int>> upd;                 // bookkeeping, applied only after the whole transaction succeeded
        std::vector<std::string> kept_logs;
        int merged = 0, evicted = 0, halved = 0, skipped = 0, raw = 0, cars = 0;
        std::vector<Ev*> gone; std::vector<std::pair<Ev*, std::vector<std::vector<int>>>> halved_g; std::vector<std::pair<Ev*, std::vector<int>>> halved_c;
        for (auto &p : sel) {
            Ev *e = p.e; int a = e->hdr_end + KEEP, b = e->end - 1;
            if (p.mode == 3 || p.mode == 4) { // r40s
                drop.push_back({e->start, e->end});
                if (p.mode == 3) lib_add(e, e->start, e->end, true);
                gone.push_back(e); evicted++; continue;
            }
            if (p.mode == 2) { drop.push_back({a, b}); lib_add(e, a, b, false); upd.push_back({e, KEEP}); halved_g.push_back({e, {}}); halved_c.push_back({e, {}}); evicted++; continue; }
            if (p.mode == 1) {                                  // halve: delete the dropped raw groups and the tail carriers
                std::vector<char> keep(b - a, 0); for (auto &g : p.groups) for (int q : g) keep[q - a] = 1;
                std::vector<int> c2; int T0 = (int)e->carpos.size();   // rev1225i #2: evenly spaced, not a prefix (keeps every centre's share)
                for (int jj = 0; jj < p.T; jj++) c2.push_back(e->carpos[(size_t)((2LL * jj + 1) * T0 / (2LL * p.T))]);
                for (int q : c2) keep[q - a] = 1;
                for (int q = 0; q < b - a;) { if (keep[q]) { q++; continue; } int r = q; while (r < b - a && !keep[r]) r++; drop.push_back({a + q, a + r}); q = r; }
                upd.push_back({e, KEEP + p.nk + p.T}); halved_g.push_back({e, p.groups}); halved_c.push_back({e, c2}); halved++; continue;
            }
            if (p.T == 0 && p.nk == 0) { drop.push_back({a, b}); lib_add(e, a, b, false); upd.push_back({e, KEEP}); halved_g.push_back({e, {}}); halved_c.push_back({e, {}}); evicted++; continue; }
            std::vector<int> idx; for (uint32_t i = 0; i < bv.cells; i++) if (bv.pos[i] >= a && bv.pos[i] < b) idx.push_back(i);
            // review rev1225f #3: cells are serialised in physical order, not position order; sort, and the body must be complete
            std::sort(idx.begin(), idx.end(), [&](int x, int y) { return bv.pos[x] < bv.pos[y]; });
            if ((int)idx.size() != b - a || (int)p.mask.size() != b - a) { skipped++; continue; }
            std::vector<int> ridx; for (int q = 0; q < b - a; q++) if (!p.mask[q]) ridx.push_back(idx[q]);
            if ((int)ridx.size() <= p.T) { skipped++; continue; }
            std::vector<int> car; std::vector<char> is_car(b - a, 0);
            std::vector<int> cp;
            for (int c = 0; c < p.T; c++) { int k = ridx[(size_t)((long)c * ridx.size() / p.T)]; car.push_back(k); is_car[bv.pos[k] - a] = 1; cp.push_back(bv.pos[k]); }
            halved_g.push_back({e, p.groups}); halved_c.push_back({e, cp});
            for (uint32_t l = 0; l < bv.n_layer; l++) merge_layer(buf, bv.koff[l], bv.voff[l], bv.k_row, bv.v_row, ridx, car, CENT);
            for (int q = 0; q < b - a;) {                       // delete every run of positions that is neither kept nor a carrier
                if (p.mask[q] || is_car[q]) { q++; continue; }
                int r = q; while (r < b - a && !p.mask[r] && !is_car[r]) r++; drop.push_back({a + q, a + r}); q = r;
            }
            if (KEEPF > 0 && kept_log_kind[e->kind]++ < 20) {   // up to 20 samples per kind   // kept runs, each cleaned to valid UTF-8 (rev1225h #2)
                std::string txt, run;
                for (int q = 0; q <= b - a; q++) {
                    if (q < b - a && p.mask[q]) { run += piece(trunk_tok[a + q]); continue; }
                    if (!run.empty()) { if (!txt.empty()) txt += " | "; txt += utf8_clean(run); run.clear(); }
                }
                kept_logs.push_back(e->kind + " @" + std::to_string(e->start) + " body=" + std::to_string(b - a) + " raw=" + std::to_string(p.nk) +
                                    " carriers=" + std::to_string(p.T) + ": " + txt.substr(0, 400));
            }
            raw += p.nk; cars += p.T; upd.push_back({e, KEEP + p.nk + p.T}); merged++;
        }
        bool ok = true;
        std::vector<int> was_restored = unrestore_all();             // drops must not cut into restored pages
        for (auto &la : lib_pend) llama_memory_seq_cp(mem, 0, LIBSEQ, la.lo, la.hi);   // cells stay, now owned by the library too
        if (merged) { ok = llama_memory_seq_rm(mem, 0, -1, -1); ok = ok && llama_state_seq_set_data(ctx, buf.data(), sz, 0) == sz; }
        for (auto &r : drop) { if (!ok) break; ok = llama_memory_seq_rm(mem, 0, r.first, r.second); }
        if (!ok) { lib_pend.clear(); for (int pi : was_restored) restore(pi); }
        if (!ok && orig.empty()) { logj("memory_error", "seq_rm failed (plain delete, no snapshot)"); return; }
        if (!ok) {
            if (!llama_memory_seq_rm(mem, 0, -1, -1) || llama_state_seq_set_data(ctx, orig.data(), sz, 0) != sz) { fprintf(stderr, "fatal: KV rollback failed\n"); exit(1); }
            logj("memory_error", "prune failed; rolled back"); return;
        }
        lib_commit(); for (int pi : was_restored) restore(pi);
        for (auto &u : upd) { u.first->pruned = true; u.first->live = u.second; }
        for (auto *g : gone) { g->gone = true; g->pruned = true; g->live = 0; g->groups.clear(); g->carpos.clear(); }
        for (auto &h : halved_g) h.first->groups = h.second;
        for (auto &h : halved_c) h.first->carpos = h.second;
        for (auto &k : kept_logs) { logj("memory_kept", utf8_clean(k)); kept_log++; }
        if (skipped) logj("memory_error", std::to_string(skipped) + " events skipped: body cells incomplete");
        pruned_now = !upd.empty() || !gone.empty();
        if (live_tokens() > BUDGET) logj("memory_over_budget", std::to_string(live_tokens() - BUDGET));
        if (forgot_now) { forgot_now = false; if (!LIB) place_marker(); }   
        logj("memory", "merged " + std::to_string(merged) + " (raw " + std::to_string(raw) + ", carriers " + std::to_string(cars) + ") / halved " + std::to_string(halved) + " / evicted " +
             std::to_string(evicted) + " event bodies",
             ", \"trunk_end\":"+std::to_string(trunk_end)+", \"recent\":"+std::to_string(RECENT)+
             ", \"latest_selected_end\":"+std::to_string(std::max_element(sel.begin(),sel.end(),
                 [](const Plan &a,const Plan &b){return a.e->end<b.e->end;})->e->end)); // r40r
    }
    // ---------- MEM: compressed memory of the external side process (duo_rt31; logic copied from mem_chat.cpp) ----------
    bool MEM = false, MEM_LOGC = false; std::string MEMDIR; int SEG = 2048;
    std::vector<llama_token> mem_sys;                 // ids of MEM/sys.txt: the ONE system prompt the side process was trained with
    int mem_nseg = 0; bool mem_pending = false; double mem_t0 = 0;   // next segment number; segment mem_nseg handed over at mem_t0, answer not applied yet
    std::vector<std::pair<int,int>> mem_holes;        // per segment: the position range its events left in the trunk
    std::map<int, std::pair<int,int>> memmap; std::vector<float> posbias;   // segment -> (first position, cells) of its memory block now in the trunk; attention bias per position
    struct MemSeg { int n; std::string text; int turn0, turn1; };   // archive for the retrieval hook: plain text, first / last heard-turn number
    std::vector<MemSeg> mem_arch;
    int mem_cells() { int c = 0; for (auto &kvp : memmap) c += kvp.second.second; return c; }
    // any failure: log it and fall back to duo_rt30's prune() for the rest of the run (never exit). Memory cells already
    // in the trunk stay; the forgetting marker would be decoded onto their positions, so it is not placed any more.
    void mem_off(const std::string &why) {
        MEM = false; mem_pending = false; if (!memmap.empty()) marker_done = true;
        logj("memory_error", why + "; MEM mode is off for the rest of the run");
    }
    // hand the oldest whole events (about SEG tokens) to the side process and delete their cells at once.
    // Thoughts / notes inside the range are deleted with it but are not part of the segment text.
    bool mem_handover() {
        int raw = 0, first = -1;
        for (size_t i = 0; i < events.size(); i++) if (!events[i].gone) { if (first < 0) first = (int)i; raw += events[i].span_cells(); } // g39m
        if (first < 0 || raw <= SEG + RECENT) return false;
        int take = 0, last = -1; std::vector<llama_token> ids; MemSeg ms{mem_nseg, "", -1, -1};
        for (int i = first; i < (int)events.size(); i++) {
            Ev &e = events[i]; if (e.gone) continue;
            if (e.end > trunk_end - RECENT) break;                       // the recent window is never handed over
            if (!is_thought(e.kind) && e.kind != "image" && e.vec_n == 0) {   // g34: a sight or a heard-as-vectors message has no text for the side process; it leaves with the range like a thought
                const int len = e.end - e.start; if (take && take + len > SEG) break;
                take += len; ids.insert(ids.end(), trunk_tok.begin() + e.start, trunk_tok.begin() + e.end);
                std::string body; for (int q = e.hdr_end; q < e.end - 1; q++) body += piece(trunk_tok[q]);
                ms.text += std::string(e.kind == "heard" ? "User: " : "Assistant: ") + utf8_clean(body) + "\n";
                if (heard_idx_of_ev[i] >= 0) { if (ms.turn0 < 0) ms.turn0 = heard_idx_of_ev[i]; ms.turn1 = heard_idx_of_ev[i]; }
            }
            last = i;
        }
        if (take == 0) return false;
        const std::string sn = std::to_string(mem_nseg); const int a = events[first].start, b = events[last].end;
        // answers of an earlier run in the same directory would be injected as if they were this run's
        if (file_exists(MEMDIR + "/state_" + sn + ".kv")) { mem_off("stale " + MEMDIR + "/state_" + sn + ".kv from an earlier run"); return false; }
        { std::ofstream o(MEMDIR + "/seg_" + sn + ".ids"); for (auto t : ids) o << t << ' '; if (!o) { mem_off("cannot write " + MEMDIR + "/seg_" + sn + ".ids"); return false; } }
        { std::ofstream o(MEMDIR + "/seg_" + sn + ".ids.done"); o << 1; if (!o) { mem_off("cannot write " + MEMDIR + "/seg_" + sn + ".ids.done"); return false; } }
        llama_memory_seq_rm(llama_get_memory(ctx), 0, a, b);
        if (percept_tier) for (int i = first; i <= last; ++i) // g39k
            if (!events[i].gone && events[i].kind == "image") tier_log("drop_mem", i);
        // g34 TODO: the memory writer must learn to take embedding spans
        for (int i = first; i <= last; i++) if (events[i].kind == "heard" && events[i].vec_n > 0 && !events[i].gone) logj("percept_not_written", "heard as vectors at " + std::to_string(events[i].start) + " left the trunk without a memory", ", \"vec\": \"" + jesc(events[i].vec_path) + "\", \"n\": " + std::to_string(events[i].vec_n));   // g34: once per event (it is gone right below)
        for (int i = first; i <= last; i++) { Ev &e = events[i]; e.gone = true; e.pruned = true; e.live = 0; e.groups.clear(); e.carpos.clear(); }
        mem_holes.push_back({a, b}); mem_arch.push_back(ms); mem_pending = true; mem_t0 = now_s();
        logj("memory_handover", "segment " + sn + ": positions " + std::to_string(a) + "-" + std::to_string(b) + " (" + std::to_string(take) + " tokens, heard turns " +
             std::to_string(ms.turn0) + "-" + std::to_string(ms.turn1) + ") handed over");
        return true;
    }
    // non-blocking: apply the answer for the pending segment if it is there. Returns true when the trunk's cells changed
    // (the caller re-places the branches). The update is INCREMENTAL as in mem_chat: only dirty blocks are re-injected.
    bool mem_poll() {
        if (!mem_pending) return false;
        const std::string sn = std::to_string(mem_nseg), kp = MEMDIR + "/state_" + sn + ".kv", jp = MEMDIR + "/state_" + sn + ".json";
        auto late = [&]() { if (now_s() - mem_t0 > 120) mem_off("side process did not answer for segment " + sn + " in 120 s"); return false; };
        if (!file_exists(kp) || !file_exists(jp)) return late();
        const double t_ap = now_s(); auto mem = llama_get_memory(ctx); const bool logc = MEM_LOGC;
        const int n0 = (int)mem_sys.size(); const llama_token PH = mem_sys[n0 - 1];
        std::ifstream jf(jp); std::string js((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
        { size_t z = js.find_last_not_of(" \t\r\n"); if (z == std::string::npos || js[z] != '}' || js.find("\"blocks\"") == std::string::npos) return late(); }   // still being written
        struct Blk { int seg, count, dirty; }; std::vector<Blk> blk; std::set<int> alive;
        for (size_t q = js.find("\"blocks\""); (q = js.find("\"seg\":", q)) != std::string::npos; q++) {
            const size_t qc = js.find("\"count\":", q), qd = js.find("\"dirty\":", q); if (qc == std::string::npos || qd == std::string::npos) return late();
            Blk b; b.seg = atoi(js.c_str() + q + 6); b.count = atoi(js.c_str() + qc + 8); b.dirty = atoi(js.c_str() + qd + 8); blk.push_back(b); alive.insert(b.seg); }
        std::ifstream kf(kp, std::ios::binary); int32_t hd[4]; kf.read((char *)hd, 16); if (!kf) return late();   // still being written
        const int n = hd[0]; if (hd[1] != 13 || hd[2] != 256 || n < 0 || n > 1000000) { mem_off("bad state file " + kp); return false; }
        std::vector<uint8_t> kv((size_t)n * 512 * 26); kf.read((char *)kv.data(), kv.size()); if (!kf) return late();
        kperm(kv, n); std::vector<Blk> dirty; int tot = 0; for (auto &x : blk) if (x.dirty) { if (x.count < 0) x.count = 0; dirty.push_back(x); tot += x.count; }
        if (tot != n) { mem_off("segment " + sn + ": dirty blocks hold " + std::to_string(tot) + " cells, file " + std::to_string(n)); return false; }
        int n_ = n; std::vector<float> cellbias(n, 0.f); std::vector<int> bcells; for (auto &d : dirty) bcells.push_back(d.count);
        if (logc) {   // one cell per merged token, + log(count) in the attention mask (patched library) instead of `count` copies
            std::vector<int> first, cnt, src; int bi = 0, used = 0;
            for (int i = 0; i < n; i++) {
                while (bi < (int)dirty.size() && i >= used + dirty[bi].count) { used += dirty[bi].count; bi++; }
                const bool same = i && src.back() == bi && !memcmp(&kv[(size_t)i * 512], &kv[(size_t)(i - 1) * 512], 512) && !memcmp(&kv[((size_t)13 * n + i) * 512], &kv[((size_t)13 * n + i - 1) * 512], 512);
                if (same) cnt.back()++; else { first.push_back(i); cnt.push_back(1); src.push_back(bi); }
            }
            const int m = (int)first.size(); std::vector<uint8_t> kv2((size_t)m * 512 * 26);
            for (int l = 0; l < 26; l++) for (int i = 0; i < m; i++) memcpy(&kv2[((size_t)l * m + i) * 512], &kv[((size_t)l * n + first[i]) * 512], 512);
            std::fill(bcells.begin(), bcells.end(), 0); cellbias.clear(); for (int i = 0; i < m; i++) { bcells[src[i]]++; cellbias.push_back(std::log((float)cnt[i])); }
            kv.swap(kv2); n_ = m;
        }
        // every check that needs no KV access comes before the first change to the trunk
        std::vector<int> off(dirty.size()); { int o_ = n0; for (size_t i = 0; i < dirty.size(); i++) { off[i] = o_; o_ += bcells[i]; } }
        for (size_t i = 0; i < dirty.size(); i++) {
            if (dirty[i].seg < 0 || dirty[i].seg >= (int)mem_holes.size()) { mem_off("segment " + sn + ": block of unknown segment " + std::to_string(dirty[i].seg)); return false; }
            const int ha = mem_holes[dirty[i].seg].first, hb = mem_holes[dirty[i].seg].second;
            if (bcells[i] > hb - ha) { mem_off("block of segment " + std::to_string(dirty[i].seg) + " (" + std::to_string(bcells[i]) + " cells) does not fit its hole (" + std::to_string(hb - ha) + ")"); return false; }
            // the moves below cannot collide only when the shift (hole - scratch position) never decreases: blocks oldest first
            if (i && ha - off[i] < mem_holes[dirty[i - 1].seg].first - off[i - 1]) { mem_off("segment " + sn + ": dirty blocks are not in segment order"); return false; }
        }
        auto drop_cells = [&](int seg) { auto it = memmap.find(seg); if (it == memmap.end()) return; llama_memory_seq_rm(mem, 0, it->second.first, it->second.first + it->second.second);
            for (int j = 0; j < it->second.second; j++) if (it->second.first + j < (int)posbias.size()) posbias[it->second.first + j] = 0.f; memmap.erase(it); };
        { std::vector<int> gone; for (auto &kvp : memmap) if (!alive.count(kvp.first)) gone.push_back(kvp.first); for (int g : gone) drop_cells(g); }
        for (auto &d : dirty) drop_cells(d.seg);
        if (n_ > 0) {
            // scratch sequence 3 (free here: place_marker() uses it only inside prune(), which is off in MEM mode): a fresh
            // copy of the trained system prompt + placeholders, never shared with another sequence while its state is read / set
            auto dec3 = [&](const std::vector<llama_token> &t, int pos) {   // like decode_seq, but a failure must not exit the engine
                for (size_t i = 0; i < t.size(); i += 256) {
                    batch.n_tokens = 0; size_t nn = std::min<size_t>(256, t.size() - i);
                    for (size_t j = 0; j < nn; j++) { int k = batch.n_tokens++; batch.token[k] = t[i + j]; batch.pos[k] = pos + (int)(i + j); batch.n_seq_id[k] = 1; batch.seq_id[k][0] = 3; batch.logits[k] = 0; }
                    if (llama_decode(ctx, batch) != 0) return false;
                }
                return true; };
            llama_memory_seq_rm(mem, 3, -1, -1); std::string err; size_t sz = 0; std::vector<uint8_t> buf; BaseView bv; std::vector<int> idx;
            if (!dec3(mem_sys, 0) || !dec3(std::vector<llama_token>(n_, PH), n0)) err = "scratch decode failed";
            if (err.empty()) { sz = llama_state_seq_get_size(ctx, 3); buf.resize(sz); if (sz == 0 || llama_state_seq_get_data(ctx, buf.data(), sz, 3) != sz) err = "get_data failed"; }
            if (err.empty()) { bv = parse_base(buf, 3); if (!bv.ok) err = "unsupported KV layout"; }
            if (err.empty()) {
                for (uint32_t i = 0; i < bv.cells; i++) if (bv.pos[i] >= n0) idx.push_back(i);
                std::sort(idx.begin(), idx.end(), [&](int x, int y) { return bv.pos[x] < bv.pos[y]; });
                if ((int)idx.size() != n_) err = "found " + std::to_string(idx.size()) + " placeholder cells, want " + std::to_string(n_);
            }
            if (err.empty()) {
                for (int l = 0; l < 13; l++) for (int i = 0; i < n_; i++) {
                    memcpy(&buf[bv.koff[l] + (size_t)idx[i] * 512], &kv[((size_t)l * n_ + i) * 512], 512);
                    memcpy(&buf[bv.voff[l] + (size_t)idx[i] * 512], &kv[((size_t)(13 + l) * n_ + i) * 512], 512);
                }
                if (!llama_memory_seq_rm(mem, 3, -1, -1) || llama_state_seq_set_data(ctx, buf.data(), sz, 3) != sz) err = "set_data failed";
            }
            if (!err.empty()) { llama_memory_seq_rm(mem, 3, -1, -1); mem_off("segment " + sn + ": " + err); return true; }   // old dirty blocks are already gone: the branches must re-sync
            // the changed blocks into the holes of their own segments. mem_chat: last block first, only upward moves (always so
            // when the engine's system prompt is at least as long as MEM/sys.txt). A shorter engine prompt gives downward
            // moves for the first blocks: those go first, in ascending order, after the scratch system prompt is removed.
            if (mem_holes[dirty[0].seg].first < off[0]) llama_memory_seq_rm(mem, 3, 0, n0);
            std::vector<int> ord;
            for (int i = 0; i < (int)dirty.size(); i++) if (mem_holes[dirty[i].seg].first < off[i]) ord.push_back(i);
            for (int i = (int)dirty.size() - 1; i >= 0; i--) if (mem_holes[dirty[i].seg].first >= off[i]) ord.push_back(i);
            for (int i : ord) {
                const int ha = mem_holes[dirty[i].seg].first, c = bcells[i]; if (c == 0) continue;
                if (ha != off[i]) llama_memory_seq_add(mem, 3, off[i], off[i] + c, ha - off[i]);
                llama_memory_seq_cp(mem, 3, 0, ha, ha + c); memmap[dirty[i].seg] = {ha, c};
                if ((int)posbias.size() < ha + c) posbias.resize(ha + c, 0.f); for (int j = 0; j < c; j++) posbias[ha + j] = logc ? cellbias[off[i] - n0 + j] : 0.f;
            }
            llama_memory_seq_rm(mem, 3, -1, -1);
        }
        if (logc) llama_mem_set_pos_bias(posbias.data(), (int)posbias.size());
        const int cells_now = mem_cells(); char ex[200];
        snprintf(ex, sizeof ex, ", \"seg\": %d, \"cells\": %d, \"blocks\": %d, \"changed_blocks\": %d, \"changed_cells\": %d, \"wait_s\": %.2f, \"apply_s\": %.2f",
                 mem_nseg, cells_now, (int)memmap.size(), (int)dirty.size(), n_, now_s() - mem_t0, now_s() - t_ap);
        logj("memory_update", "segment " + sn + ": " + std::to_string(cells_now) + " cells in " + std::to_string(memmap.size()) + " blocks (" + std::to_string(dirty.size()) + " blocks / " +
             std::to_string(n_) + " cells changed), applied " + std::to_string(now_s() - mem_t0).substr(0, 5) + " s after the hand-over", ex);
        mem_nseg++; mem_pending = false; return true;
    }
    // retrieval hook (simple first version): the archived segment sharing most character bigrams with the heard line;
    // returns the note text, up to 300 characters around its best-matching sentence
    std::string mem_retrieve(const std::string &heard, int &seg, int &best) {
        const auto Q = bigram_set(heard); seg = -1; best = 0; const MemSeg *bs = nullptr;
        for (auto &m : mem_arch) { int c = shared_bigrams(Q, m.text); if (c > best) { best = c; bs = &m; } }
        if (!bs || best < 3) return "No relevant text found.";
        seg = bs->n; const std::string &t = bs->text; size_t s0 = 0, bl = 0, bh = t.size(); int bc = -1;
        auto delim = [&](size_t i) -> size_t { return t[i] == '\n' || t[i] == '.' || t[i] == '!' || t[i] == '?' ? 1 : 0; };
        for (size_t i = 0; i < t.size();) {
            const size_t d = delim(i); if (!d && i + 1 < t.size()) { i++; continue; }
            const size_t e = d ? i + d : t.size(); int c = shared_bigrams(Q, t.substr(s0, e - s0)); if (c > bc) { bc = c; bl = s0; bh = e; } s0 = e; i = e;
        }
        std::vector<size_t> cs; for (size_t i = 0; i < t.size(); i++) if (((unsigned char)t[i] & 0xC0) != 0x80) cs.push_back(i);   // character starts
        const int N = (int)cs.size(), ia = (int)(std::lower_bound(cs.begin(), cs.end(), bl) - cs.begin()), ib = (int)(std::lower_bound(cs.begin(), cs.end(), bh) - cs.begin());
        int lo = std::max(0, ia - std::max(0, 300 - (ib - ia)) / 2), hi = std::min(N, lo + 300); lo = std::max(0, hi - 300);
        std::string ex = t.substr(cs[lo], (hi < N ? cs[hi] : t.size()) - cs[lo]); for (char &c : ex) if (c == '\n') c = ' ';
        while (!ex.empty() && ex.back() == ' ') ex.pop_back();
        // relevance floor: at least 30 % of the heard line's bigrams must occur in the excerpt (never-said questions reach ~0.27 at
        // their 90th percentile against a 19k-line archive, answerable ones 0.24 at their 10th: measured 2026-12-27 on memlong5)
        if (Q.empty() || shared_bigrams(Q, ex) < 0.3 * (double)Q.size()) { seg = -1; return "No relevant text found."; }
        return "Retrieved text: " + ex;
    }
    // MEM: end

    // r40: always clear before a copy (including after K16 eviction).
    void clear_branch() {
        if (!llama_memory_seq_rm(llama_get_memory(ctx),1,-1,-1)) throw std::runtime_error("seq 1 clear failed");
    }
    // r40b: hiding the last event can shorten the copied KV by a whole message.
    // r40j: one contiguous seq-0 removal. Never reuse a range handed to MEM.
    bool drop_tick(int i) {
        auto &a=events.at(i), &b=events.at(i+1);
        if (a.gone || a.kind!="tick" || b.kind!="thought" || a.end!=b.start) return false;
        if (!llama_memory_seq_rm(llama_get_memory(ctx),0,a.start,b.gone?a.end:b.end))
            throw std::runtime_error("tick seq_rm failed");
        for (int j:{i,i+1}) {
            auto &e=events[j];
            e.gone=e.pruned=true; e.live=0; evK.erase(j);
        }
        return true;
    }
    int place_branch(const std::vector<int> &hide) {
        clear_branch();
        auto mem=llama_get_memory(ctx);
        llama_memory_seq_cp(mem,0,1,-1,-1);
        for (int i:hide) {
            const auto &ev=events.at(i);
            if (!ev.gone && !llama_memory_seq_rm(mem,1,ev.start,ev.end))
                throw std::runtime_error("seq 1 speech prefix removal failed");
        }
        return llama_memory_seq_pos_max(mem,1)+1;
    }
    const float *last_logits=nullptr; // r40i
    // r40i: HEAD_PROBE=1: at "<|start|>assistant to=" log P of each recipient's first token and dump trunk + header ids
    void probe_header(const std::string &dir,int branch_pos) {
        using namespace std; const string start=g39::start;
        if (!last_logits) return;
            const int nv=llama_vocab_n_tokens(vocab); const float *lg=last_logits; float mx=*std::max_element(lg,lg+nv); double z=0;
            for (int i=0;i<nv;++i) z+=std::exp(double(lg[i]-mx));
            const auto base=tok(start+" to"); string pr;
            for (string r:{"commentary","self","user","web_search","game_set_goal","set_goal","act","look"}) { // r40q
                auto t=tok(start+" to="+r); if (t.size()<=base.size()) continue;
                pr+=(pr.empty()?"":", ")+string("\"")+r+"\":"+to_string(std::exp(double(lg[t[base.size()]]-mx))/z);
            }
            int top=int(std::max_element(lg,lg+nv)-lg);
            logj("head_probe",piece(top),", \"p\":{"+pr+"}, \"pos\":"+to_string(branch_pos));
            ofstream f(dir+"/head_ids.jsonl",ios::app); f<<"{\"ids\":[";
            for (size_t i=0;i<trunk_tok.size();++i) f<<(i?",":"")<<trunk_tok[i];
            for (auto t:base) f<<","<<t;
            f<<"]}\n";
    }
    int next_token(const std::vector<int> &ids,int pos,bool retry_header,bool skip_self) { // r40r
        static const std::string branch="branch"; // r40f: includes rebase
        decode_seq(ids,1,pos,true,nullptr,0,0,&branch);
        const float *p=llama_get_logits_ith(ctx,-1);
        if (!p) throw std::runtime_error("missing logits");
        last_logits=p; // r40i
        int exclude=-1;
        if (skip_self) { // r40r: Glimmer has a single =self token after " to".
            auto ids_self=tok("=self");
            if (ids_self.size()==1 && piece(ids_self[0])=="=self") exclude=ids_self[0];
        }
        return pick40(p,llama_vocab_n_tokens(vocab),retry_header,exclude);
    }
};
#endif
// r40: production and CPU test drive this exact same state machine.
namespace r40 {
using namespace std;
using g39::start;
using g39::message;
const string eom="<|eom|>", eot="<|eot|>";
int env_i(const char *key,int fallback) {
    auto v=getenv(key);
    return v && *v ? atoi(v) : fallback;
}
// r40k: only early speech moves the deadline grid. Decode overruns skip missed beats.
double seconds_env(const char *key,double fallback) {
    auto v=getenv(key);
    if (!v || !*v) return fallback;
    char *end=nullptr;
    double x=strtod(v,&end);
    if (*end || !isfinite(x) || x<0) throw runtime_error(string("invalid ")+key);
    return x;
}
const string user_header="<|start|>user<|message|>";
string tick_time(time_t wall) {
    tm local{};
    localtime_r(&wall,&local);
    char buf[16];
    strftime(buf,sizeof buf,"[%H:%M:%S]",&local);
    return buf;
}
// r40k: same g34 file validation for all input embeddings, including glance.
template<class Vec>
string read_vec(Vec &p,int D) {
    std::ifstream f(p.path, std::ios::binary | std::ios::ate); const long long sz = f ? (long long)f.tellg() : -1;   // g34
    if (p.n <= 0 || p.n > 2048) return "n " + std::to_string(p.n) + " is outside 1..2048";   // g34
    if (sz != (long long)p.n * D * 4) return "file has " + std::to_string(sz) + " bytes, expected n * " + std::to_string(D) + " * 4 = " + std::to_string((long long)p.n * D * 4);   // g34
    p.v.resize((size_t)p.n * D); f.seekg(0); if (!f.read((char *)p.v.data(), (std::streamsize)sz)) return "cannot read the file";   // g34
    for (float x : p.v) if (!std::isfinite(x)) return "a value is not finite";   // g34: one NaN would poison every later position of the trunk
    return "";   // g34
}
vector<string> percept_fields(const string &line) {
    vector<string> fields;
    size_t a=0,b;
    while ((b=line.find('\t',a))!=string::npos) {
        fields.push_back(line.substr(a,b-a));
        a=b+1;
    }
    fields.push_back(line.substr(a));
    return fields;
}
bool glance_row(const vector<string> &w,bool batching) {
    return batching && w.size()==5 && w[0]=="VEC" && w[1]=="glance";
}
string tick_prefix_for(const g39::Heard &line) {
    if (line.who!="game") return line.prefix(); // r40q
    const char *prefix=getenv("GAME_PREFIX");
    return prefix ? prefix : "(Game)";
}
// r40q: keep the r40j tick default distinct from the non-tick sight prefix.
string tick_sight_prefix() {
    const char *prefix=getenv("PERCEPT_PREFIX");
    return prefix ? prefix : "(Game view)";
}
// r40k: remove only recognized feeder stamps, independently on every line.
string tick_body(const g39::Heard &line) {
    const auto &t=line.text;
    auto end=t.find("] ");
    if (!t.empty() && t.front()=='[' && end<=40) {
        string stamp=t.substr(1,end-1);
        if (g32_hm(stamp) || (stamp.size()==8 && stamp[5]==':' &&
            g32_hm(stamp.substr(0,5)) && g32_hm(stamp.substr(3))) ||
            (stamp.size()>17 && stamp[4]=='-' && stamp[7]=='-' && stamp[10]==' ' &&
             g32_hm(stamp.substr(11,5)) && stamp[16]==' '))
            return tick_prefix_for(line)+t.substr(end+2);
    }
    return tick_prefix_for(line)+t;
}
// r40k: retain at most two pending visual payloads even through long decoding.
template<class Vec>
void queue_visual(vector<Vec> &queue,Vec p,bool batching) {
    if (batching) for (auto &old:queue) if (old.glance==p.glance) {
        old=move(p);
        return;
    }
    queue.push_back(move(p));
}
struct TickBatch {
    string text;
    bool heard=false, sight=false, glance=false;
    int lines=0, users=0;
    void add(const g39::Heard &line) {
        text+="\n"+tick_body(line); // r40k
        ++lines; heard=true; users+=line.who=="user";
    }
};
struct Speech {
    int id=-1, done=0;
    string header, ending, audible;
    vector<string> sent;
    // r40o: code belongs to the gap before clause k (k == sent.size() at
    // the tail). Never give it a playback id or include it in say_end.
    struct Fence { int k; size_t offset; string raw; };
    vector<Fence> shown;
    static string join(const string &a,const string &b) {
        if (a.empty() || b.empty() || a.back()=='\n') return a+b;
        if (SayFilter::lead(b,true)==-2) return a+"\n"+b;
        return g36_join(a,b);
    }
    string delivered(int first,int k,const string &speech) const {
        string part;
        size_t pos=0;
        for (auto &f:shown) {
            if (f.k<first || f.k>k) continue;
            // CUT can skip unacknowledged clauses. Keep only their shown code.
            size_t at=f.k==k?f.offset:0;
            if (at>speech.size()) break;
            part+=speech.substr(pos,at-pos);
            part=join(part,f.raw);
            pos=at;
        }
        return part+speech.substr(pos);
    }
    string context() const {
        string s;
        for (int k=0;k<int(sent.size());++k) s=join(s,delivered(k,k,sent[k]));
        return join(s,delivered(int(sent.size()),int(sent.size()),""));
    }
    vector<int> committed;
    string segment, last_end;
    double since=0;
    string fields(int k=-1) const {
        return ", \"say\":"+to_string(id)+(k<0?"":", \"k\":"+to_string(k));
    }
    string all() const {
        string s;
        for (auto &x:sent) s=g36_join(s,x);
        return s;
    }
};

template<class Backend> struct Stream {
    Backend &E;
    g39::Tools &tools;
    string dir;
    const bool clause=env_i("CLAUSE",1), played=clause || env_i("PLAYED",0);
    const bool head_sample=env_i("RT40_HEAD_SAMPLE",0); // r40h
    const bool body_sample=env_i("RT40_BODY_SAMPLE",0); // r40l
    const bool head_probe=env_i("HEAD_PROBE",0); // r40i
    int ahead=max(1,env_i("CLAUSE_AHEAD",2)), cap=max(1,env_i("RT40_MAX_BLOCK",400));
    bool active=false, dirty=true, cutting=false;
    string channel="idle", header, body, interrupted;
    // r40r: keep both complete blocks. Only constrain the next recipient
    // after an exact repeat within one uninterrupted assistant turn.
    const bool self_guard=env_i("RT40_SELF_GUARD",0)==1; // r40t
    string last_self;
    bool repeated_self=false;
    int bad=0, count=0, total=0, serial=0, next=0, branch_pos=0; // r40b: absolute next position on seq 1
    double began=0, selected=0, cut_at=0;
    vector<int> tail;
    deque<Speech> mouth;
    SayFilter filter;
    ClauseCut splitter;
    size_t fed=0;
    // r40c: opt-in test hook only, never a channel selection policy.
    const bool force_enabled=env_i("RT40_FORCE",0)==1;
    streamoff force_offset=0;
    deque<int> forced;
    bool forcing=false, coaching=false; // r40w: only force fixtures override turn handoff
    bool waiting_tool=false, heard_header=false; // r40d: wait for input, one force opportunity per heard turn
    bool puppet=env_i("RT40_PUPPET",0)==1, resume_own=false;
    Hidden *hidden;
    Stream(Backend &engine,g39::Tools &t,string d,Hidden *snapshots=nullptr)
        :E(engine),tools(t),dir(d),hidden(snapshots) {
        if (hidden) hidden->immediate=puppet;
        splitter.FIRST_MIN=env_i("CLAUSE_FIRST_MIN",4);
        splitter.MIN=env_i("CLAUSE_MIN",16);
        splitter.MAX=env_i("CLAUSE_MAX",48);
        splitter.HARD=env_i("CLAUSE_HARD",64);
    }
    // r40j: zero leaves all legacy input and memory paths alone.
    double period=input_clock.enabled?1:seconds_env("TICK_S",0), ready=0, keep_s=period?seconds_env("EMPTY_KEEP_S",60):60;
    int keep_chars=env_i("EMPTY_KEEP_CHARS",0), candidate=-1;
    long long beat=0;
    size_t arrivals=0;
    deque<pair<double,int>> expiry;
    bool idle() const { return !active && !waiting_tool && !cutting; }
    // r40y: keep the fresh header staged for fallback, but accept input as if idle.
    const double coach_hold=seconds_env("RT40_COACH_HOLD",0);
    double hold_start=-1;
    bool holding() const { return hold_start>=0; }
    bool accepts_input() const { return idle() || ((holding() || (puppet && !active)) && !cutting); }
    void end_hold(const string &reason,double now) {
        if (!holding()) return;
        E.logj("coach_hold","end",", \"start_s\":"+to_string(hold_start)+
               ", \"reason\":\""+reason+"\", \"wait_s\":"+to_string(now-hold_start));
        hold_start=-1;
    }
    void heard_committed(int users) {
        inserted("heard");
        if (puppet || !coach_hold || !users) return;
        double now=now_s();
        for (int i=0;i<users;++i) {
            end_hold("new_user",now);
            hold_start=now;
            E.logj("coach_hold","start",", \"start_s\":"+to_string(now));
        }
    }
    // r40v: keep private text outside heard batching, clocks and echo checks.
    const bool inner_enabled=env_i("RT40_INNER",1)!=0;
    const bool inner_say_enabled=env_i("RT40_INNER_SAY",1)!=0;
    const bool inner_tool_enabled=env_i("RT40_INNER_TOOL",1)!=0;
    struct Injection { g39::Call call; g39::Json args; };
    deque<Injection> pending_calls;
    vector<string> pending_inner;
    deque<string> pending_say;
    // r40z: discard speculative tokens only. A mouth already on air still
    // owns its playback receipts, and coach model's current utterance can finish.
    void set_puppet(bool on) {
        if (on==puppet) return;
        if (input_clock.enabled && !on) {
            E.logj("control_rejected","RT40_CLOCK=input requires RT40_PUPPET=1");
            return;
        }
        if (on) {
            end_hold("puppet",now_s());
            if (active && !coaching) {
                if (speaking()) interrupt();
                else {
                    E.clear_branch();
                    active=forcing=false; forced.clear(); channel="idle";
                }
            }
            last_self.clear(); repeated_self=false; bad=0; candidate=-1;
        }
        puppet=on;
        resume_own=!on;
        if (hidden) hidden->immediate=on;
        E.logj("puppet_mode","",on?", \"on\":true":", \"on\":false");
    }
    string puppet_field() const { return puppet?", \"puppet\":true":""; }
    void inbox(const string &raw,vector<string> &heard,bool &speech) {
        auto first=raw.find_first_not_of(" \t\r\n");
        if (first!=string::npos && raw[first]=='{') {
            auto j=g39::Ordered::parse(raw,nullptr,false);
            if (j.is_object() && j.contains("who") && j["who"]=="control" && j["op"]=="puppet") {
                if (j["on"].is_boolean()) set_puppet(j["on"].get<bool>());
                return;
            }
            if (j.is_object() && j.contains("who") && j["who"]=="inner_tool") {
                string name=j["name"].is_string()?j["name"].get<string>():"";
                g39::Call c;
                string reason=inner_tool_enabled?tools.render_call(name,j["args"],c):"RT40_INNER_TOOL=0";
                if (reason.empty()) pending_calls.push_back({std::move(c),j["args"]});
                else E.logj("inner_tool_rejected",reason,", \"name\":"+g39::Json(name).dump()+
                            ", \"reason\":"+g39::Json(reason).dump());
                return;
            }
        }
        if (inner_enabled || inner_say_enabled || period) {
            auto line=g39::inbox_line(raw);
            if (inner_enabled && line.who=="inner") {
                pending_inner.push_back(std::move(line.text));
                return;
            }
            if (inner_say_enabled && line.who=="inner_say") {
                pending_say.push_back(std::move(line.text));
                return;
            }
            if (period && line.who!="game") speech=true;
        }
        heard.push_back(raw);
    }
    // Snapshot before tick/heard: inserted() may already have staged a header,
    // but no token of that branch has been generated until step().
    bool inner_pending() const { return !pending_inner.empty() ||
        (tools.pending.empty() && (!pending_calls.empty() || !pending_say.empty())); }
    bool inner_ready() const { return inner_pending() && accepts_input(); }
    void flush_inner(bool ready_before_input) {
        if (!ready_before_input || !inner_pending() || cutting || (waiting_tool && !holding() && !puppet) ||
            (active && (channel!="header" || total))) return;
        if (!pending_inner.empty()) {
            string text=std::move(pending_inner.front());
            for (size_t i=1;i<pending_inner.size();++i) text+="\n"+pending_inner[i];
            pending_inner.clear();
            commit(start+" to=self"+message,text,"thought",eom);
            E.logj("inner",text,puppet_field());
        }
        candidate=-1;
        last_self.clear(); repeated_self=false; bad=0;
        if (!puppet) begin();
        // Progress/heard may wake the branch while the actual request is outstanding.
        if (!tools.pending.empty()) return;
        while (!pending_calls.empty()) {
            auto injection=std::move(pending_calls.front());
            auto &c=injection.call;
            pending_calls.pop_front();
            heard_header=false;
            if (puppet) begin(true);
            header=std::move(c.header); choose(); body=std::move(c.body);
            finish(c.end,false,false,&injection.args);
            if (waiting_tool) return;
            // A visible cap receipt is synchronous. The fresh header may speak now.
        }
        // r40w: one utterance per turn. Only playback may commit said/said_cut.
        if (!pending_say.empty()) {
            string text=std::move(pending_say.front());
            pending_say.pop_front();
            heard_header=false;
            if (holding()) end_hold("inner_say",now_s());
            E.logj("inner_say",text,puppet_field());
            if (puppet) begin(true);
            header=start+" to=user"+message;
            choose();
            auto ids=E.tok(text,false);
            forced.assign(ids.begin(),ids.end());
            coaching=true;
        }
    }
    // r40k: early speech starts a fresh interval. Missed deadlines never queue.
    double shift=0;
    bool due(double now,bool available=true,bool speech=false) {
        if (!period) return false;
        const bool send=input_clock.enabled || (available && accepts_input());
        if (input_clock.enabled) ++beat; // called exactly once per explicit delimiter
        else {
            const bool early=now<ready+shift+(beat+1)*period;
            if (early && !(send && speech)) return false;
            if (early) {
                ++beat;
                shift=now-ready-beat*period;
            } else beat=max(beat+1,(long long)floor((now-ready-shift)/period));
        }
        E.logj("tick","",", \"n\":"+to_string(beat)+", \"inputs\":"+to_string(arrivals)+
               ", \"idle\":"+(send?"true":"false"));
        arrivals=0;
        return send;
    }
    // r40n: full stamp on the first delivered beat and on day or zone changes.
    int last_day=-1;
    string last_zone;
    const bool short_stamps=input_clock.enabled && env_i("STAMP_RULE",0);
    time_t last_stamp=0;
    string time_line(time_t wall) {
        tm lt{};
        localtime_r(&wall,&lt);
        int day=lt.tm_year*1000+lt.tm_yday;
        string zone=g32_tz(lt);
        bool full=last_day==-1 || last_day!=day || last_zone!=zone;
        last_day=day; last_zone=zone;
        if (full) { last_stamp=wall; return g32_full(wall); }
        // Keep r40n seconds between STAMP_RULE's five-minute markers.
        if (short_stamps && difftime(wall,last_stamp)>=300) {
            last_stamp=wall;
            return g32_short(wall);
        }
        return tick_time(wall);
    }
    void send_tick(const TickBatch &batch,const string &clock,bool framed=false) {
        if (framed) commit("","","tick_frame",eot);
        else commit(user_header,clock+batch.text,batch.lines?"heard":"tick",eot);
        if (batch.heard) heard_committed(batch.users);
        else if (batch.sight || batch.glance) inserted("percept");
        if (!batch.lines) {
            inserted("tick");
            if (keep_chars>0) candidate=int(E.events.size())-1;
        }
    }
    // r40k: game, sight, glance, then the original interleaved text/voice FIFO.
    template<class PVec,class Image>
    void assemble_tick(const vector<string> &pending_heard,vector<PVec> &visuals,
                       map<string,PVec> &vec_wait,const string &tick_prefix,
                       int IMG_PH,int PERCEPT_KEEP,time_t wall,Image commit_image) {
        TickBatch batch;
        const string clock=time_line(wall);
        const bool mixed=visuals.size()+vec_wait.size()>0 &&
                         visuals.size()+pending_heard.size()>1;
        if (!pending_heard.empty()) E.unrestore_all();
        if (mixed) commit(user_header,clock,"tick_frame","");
        auto emit=[&](PVec &p,bool heard) {
            const g39::Heard voice{"",p.who};
            const string kind=heard?"heard":p.glance?"glance":"image";
            const string prefix=heard?tick_prefix_for(voice):p.glance?"(Glance)":tick_prefix;
            const string lead=(mixed?string():clock)+"\n";
            if (p.img) {
                if (!commit_image(lead,p.path,mixed)) return;
            } else {
                if (p.low.n) p.low.v.insert(p.low.v.end(),p.v.begin(),p.v.end());
                if (!E.commit(mixed?"":user_header,lead+prefix,kind,p.low.n?&p.low.v:&p.v,
                              p.low.n+p.n,p.path,IMG_PH,mixed?"":eot,p.low.n)) {
                    E.logj("percept_error","vector decode failed",", \"path\": \""+jesc(p.path)+"\"");
                    return;
                }
                auto fields=", \"n\":"+to_string(p.n)+", \"stamp\":\""+jesc(p.stamp)+"\"";
                E.logj("percept_vec",p.path,", \"vkind\":\""+(kind=="image"?"sight":kind)+"\""+fields);
                if (heard) E.logj("heard","",fields+voice.fields());
            }
            ++batch.lines;
            if (heard) { batch.heard=true; batch.users+=voice.who=="user"; }
            else if (p.glance) batch.glance=true; // vec_n excludes this event from mem_handover
            else {
                batch.sight=true;
                if (E.percept_tier) E.sights.emplace(int(E.events.size())-1,typename Backend::Sight{now_s(),p.stamp});
            }
        };
        auto speech=[&](bool game) {
            for (const auto &raw:pending_heard) {
                auto it=vec_wait.find(raw);
                if (it!=vec_wait.end()) {
                    if ((it->second.who=="game")==game) emit(it->second,true);
                    continue;
                }
                auto line=g39::inbox_line(raw);
                if ((line.who=="game")!=game) continue;
                batch.add(line);
                if (mixed) { commit("",batch.text,"heard",""); batch.text.clear(); }
                E.logj("heard",line.text,line.fields());
            }
        };
        speech(true);
        for (bool glance:{false,true}) for (auto &p:visuals) if (p.glance==glance) emit(p,false);
        speech(false);
        if (mixed && !batch.lines && !E.uncommit_last(int(E.events.size())-1))
            throw runtime_error("cannot roll back empty tick frame");
        if (!mixed && batch.lines && (!visuals.empty() || !vec_wait.empty())) {
            E.prune();
            if (batch.heard) heard_committed(batch.users);
            else inserted("percept");
        } else send_tick(batch,clock,mixed && batch.lines);
        if (batch.heard) E.lib_select();
        if (batch.sight && !E.percept_tier) E.percept_evict(PERCEPT_KEEP);
    }
    void expire(double now) {
        while (!expiry.empty() && expiry.front().first<now) {
            int i=expiry.front().second;
            expiry.pop_front();
            if (E.drop_tick(i)) {
                dirty=true;
                E.logj("tick_pruned","",", \"event\":"+to_string(i));
            }
        }
    }
    bool speaking() const { return channel=="user" || channel=="commentary"; }
    int outstanding() const {
        int n=0;
        for (auto &m:mouth) n+=int(m.sent.size())-m.done;
        return n;
    }
    void begin(bool injected=false) {
        if (puppet && !injected) { channel="idle"; return; }
        active=true; dirty=true; channel="header"; header=start; body.clear();
        began=now_s(); selected=began; count=total=0; tail=E.tok(start);
    }
    void commit(const string &h,const string &b,const string &kind,const string &end) {
        E.commit(h,b,kind,nullptr,0,"",0,end);
        dirty=true;
        E.prune();
    }
    // The event envelope already owns "kind". Preserve it and expose payload.kind.
    void inserted(const string &kind,bool wake=true) {
        candidate=-1; // r40j: intervening input disqualifies the pair
        string at=interrupted.empty()?channel:interrupted;
        E.logj("inserted",kind,", \"at_channel\":\""+at+"\", \"input_kind\":\""+kind+"\", \"payload\":{\"kind\":\""+kind+"\"}");
        interrupted.clear(); bad=0;
        last_self.clear(); repeated_self=false; // r40r
        // r40d: even a sight with idle wake disabled can resume a suspended call.
        if (kind=="heard") heard_header=true;
        if (wake || active || waiting_tool) begin();
        waiting_tool=false;
    }
    void tool_input(const string &text,bool final) {
        auto msg=g39::result(tools.name,text);
        string kind=final?"tool_result":"tool_progress";
        commit(msg.first,msg.second,kind,eot);
        E.logj(kind,text,tools.pending_fields);
        if (final) { tools.pending.clear(); tools.pending_fields.clear(); }
        inserted(kind);
        // The previous branch has stopped. Consume the queue before the first resumed token.
        if (final) flush_inner(true);
    }
    void dispatch(const string &ending,const g39::Json *injected=nullptr) {
        g39::Call c;
        if (!g39::parse(header+body+ending,c) || body.find("<|")!=string::npos || E.utf8_clean(body)!=body) {
            E.logj("tool_probe",body.substr(0,300)); return;
        }
        if (!tools.pending.empty()) { E.logj("tool_busy",c.name); waiting_tool=true; return; }
        const string by=injected?"puppet":"self";
        if (tools.capped(now_s(),c.name)) { // r40u: synchronous feedback, no outbound request
            string fields=tools.cap_visible?", \"visible\":true":"";
            if (injected) fields+=", \"injected\":true, \"args\":"+injected->dump();
            E.logj("tool_capped",c.name,fields);
            if (!tools.cap_visible) return;
            // r40zb: pair the local receipt without issuing a request or consuming quota.
            const string local=tools.event_fields(tools.request(c,by).dump());
            commit(c.header,c.body,"tool_call",c.end);
            E.logj("tool_call","",local);
            const string text="Rate limit reached. Call skipped.";
            auto msg=g39::result(c.name,text);
            commit(msg.first,msg.second,"tool_result",eot);
            E.logj("tool_result",text,local+", \"capped\":true");
            inserted("tool_result",false); // finish() resumes once, including for a tool ending in eot
            return;
        }
        commit(c.header,c.body,"tool_call",c.end);
        auto issued=tools.issue(c,now_s(),by);
        string request=issued.dump();
        if (injected) { // Keep original JSON types in the coaching log only.
            issued["args"]=*injected;
            string audit=issued.dump();
            E.logj("inner_tool","",", "+audit.substr(1,audit.size()-2)+puppet_field());
        }
        E.logj("tool_call","",tools.pending_fields);
        ofstream out(dir+"/tool_calls.jsonl",ios::app);
        if (!(out<<request<<endl)) throw runtime_error("tool_calls.jsonl write failed");
        waiting_tool=true; // r40d: no assistant header until the next insertion
    }
    void choose() {
        channel="bad"; selected=now_s();
        for (string name:{"self","commentary","user"})
            if (header==start+" to="+name+message) channel=name;
        for (auto &name:tools.names)
            if (header==start+" to="+name+message) channel="tool";
        if (speaking()) {
            filter.reset(); splitter.reset(); fed=0;
            mouth.emplace_back();
            auto &m=mouth.back(); m.header=header; m.id=serial++;
            E.logj("say_start","",m.fields()+", \"channel\":\""+channel+"\"");
        }
    }
    // r40c: consume one complete JSONL row only at a fresh header boundary.
    void poll_force() {
        ifstream f(dir+"/force.jsonl",ios::binary);
        if (!f || !f.seekg(force_offset)) return;
        string line;
        while (getline(f,line) && !f.eof()) {
            const streamoff next_offset=f.tellg(); // r40d: leave a gated row at the head of the queue
            auto j=g39::Json::parse(line,nullptr,false);
            if (!j.is_object() || !j["text"].is_string() ||
                (j.contains("after") && j["after"]!="heard" && j["after"]!="now") ||
                !(j["channel"]=="commentary" || j["channel"]=="user" || j["channel"]=="self")) {
                force_offset=next_offset;
                E.logj("force_invalid",line);
                continue;
            }
            if (!heard_header && j["after"]!="now") return; // r40d: default after=heard
            force_offset=next_offset;
            string name=j["channel"], text=j["text"];
            if (!active) begin();
            E.logj("forced_block",text,", \"channel\":\""+name+"\"");
            header=start+" to="+name+message;
            choose();
            auto ids=E.tok(text,false);
            forced.assign(ids.begin(),ids.end());
            forcing=true;
            return;
        }
    }
    void feed(bool final) {
        // Hold an incomplete UTF-8 suffix across token boundaries.
        size_t end=body.size();
        if (!final) for (size_t i=end; i>fed && end-i<3; --i) {
            unsigned char c=body[i-1];
            if ((c&0xc0)==0x80) continue;
            size_t need=c<128?1:c<224?2:c<240?3:4;
            if (end-i+1<need) end=i-1;
            break;
        }
        string clean=E.utf8_clean(body.substr(fed,end-fed));
        fed=end;
        auto &m=mouth.back();
        if (clause) g36_feed(filter,splitter,clean,final);
        else {
            string add=filter.feed(clean,final);
            if (!add.empty()) E.logj("say_tok",add);
            splitter.cur+=add;
            if (final && !splitter.cur.empty()) splitter.out.push_back({false,splitter.cur});
            for (auto &x:filter.shown) splitter.out.push_back({true,x.text,0,x.raw,x.offset}); // r40o
            filter.shown.clear();
        }
        for (auto &x:splitter.out) {
            if (x.code) {
                m.shown.push_back({clause?int(m.sent.size()):0,x.offset,x.raw}); // r40o
                E.logj("shown",x.text,m.fields()+", \"code\":\""+jesc(x.text)+"\""); continue; }
            if (m.done==int(m.sent.size())) m.since=now_s();
            m.sent.push_back(x.text);
            if (clause) E.logj("say_clause",x.text,m.fields(int(m.sent.size())-1));
        }
        splitter.out.clear();
    }
    // r40: extend the newest said message on each DONE. If a thought or tool
    // intervened, keep that event and start a new segment (as in g36).
    void acknowledge(Speech &m,string part,const string &kind,const string &end) {
        if (!m.committed.empty() && E.uncommit_last(m.committed.back())) {
            part=Speech::join(m.segment,part); // r40o
            m.committed.pop_back();
        }
        if (part.empty()) return;
        commit(m.header,part,kind,end);
        m.committed.push_back(int(E.events.size())-1);
        m.segment=part; m.last_end=end;
    }
    void drain() {
        while (!mouth.empty()) {
            auto &m=mouth.front();
            if (m.ending.empty() || m.done!=int(m.sent.size())) break;
            // r40o: the last DONE may have arrived before the closing fence.
            string tail=m.delivered(m.done,m.done,"");
            m.audible=Speech::join(m.audible,tail);
            if (!m.audible.empty()) {
                if (m.committed.empty()) acknowledge(m,m.audible,"said",m.ending);
                else if (!tail.empty()) acknowledge(m,tail,"said",m.ending);
                else if (m.last_end!=m.ending) acknowledge(m,"","said",m.ending);
                E.logj("said",m.audible,m.fields()+", \"n\":"+to_string(m.done));
            }
            if (cutting) E.logj("said_cut_resolved",m.audible,m.fields());
            mouth.pop_front();
            if (!mouth.empty()) mouth.front().since=now_s();
        }
        if (mouth.empty()) cutting=false;
    }
    void finish(string end,bool cut=false,bool capped=false,const g39::Json *injected=nullptr) {
        const bool was_forced=forcing; // r40c: discard any unsent tail on interruption.
        forcing=coaching=false; forced.clear();
        const int empty_event=candidate; candidate=-1; // r40j: only the first block counts
        if (channel=="header") channel=cut?"header_cut":"bad"; // r40p
        string fields=", \"channel\":\""+channel+"\", \"tokens\":"+to_string(count)+
            ", \"ms\":"+to_string(int(1000*(now_s()-began)))+", \"channel_t\":"+to_string(selected);
        if (capped) E.logj("block_cap","",fields);
        E.logj("block",(channel=="bad" || channel=="header_cut")?header+body:body,fields); // r40p
        E.clear_branch(); active=false;
        bool track=self_guard && channel=="self" && !cut && !capped && !was_forced && end==eom && !body.empty(); // r40t
        repeated_self=track && body==last_self; // r40r
        last_self=track?body:string();
        if (channel=="self") {
            commit(header,body,"thought",end);
            E.logj(cut?"thought_cut":"thought",body);
            if (empty_event>=0 && !cut && !was_forced && end==eot &&
                int(E.events.size())==empty_event+2 && int(ClauseCut::chars(body).size())<=keep_chars)
                expiry.emplace_back(now_s()+keep_s,empty_event); // r40j
        } else if (speaking()) {
            if (!cut) feed(true);
            auto &m=mouth.back(); m.ending=end;
            E.logj("say_end",m.all(),m.fields()+", \"n\":"+to_string(m.sent.size()));
            // r40o: a display-only message needs no receipt, even if an older
            // message is still playing. Commit before the next branch begins.
            if (m.sent.empty() && !m.shown.empty()) {
                string shown=m.context();
                acknowledge(m,shown,"said",end);
                E.logj("said",shown,m.fields()+", \"n\":0");
                mouth.pop_back();
            } else if (!played) {
                m.done=int(m.sent.size());
                if (m.done) m.audible=m.delivered(0,0,m.sent.front());
            }
            drain();
        } else if (channel=="tool") {
            if (!cut && !capped) dispatch(end,injected);
        } else if (!cut) E.logj("bad_header",header);
        bad=channel=="bad"?bad+1:0;
        if (waiting_tool) { channel="tool_wait"; return; } // r40d: playback still drains, no idle signal
        if (!cut && bad<=2 && (was_forced || !(end==eot && channel!="tool"))) begin(); // r40c: resume after injection; r40g: any <|eot|> hands the turn back (self+eot = looked, stays silent)
        else {
            channel="idle";
            if (!cut) E.logj("think_stats",""); // run_scenario's idle signal
        }
    }
    // r40d: defer passive inputs through speech generation, never through playback.
    bool prepare_input(bool heard) {
        if (cutting || (!heard && speaking())) return false;
        interrupt(heard);
        return true;
    }
    void interrupt(bool cut_mouth=true) {
        if (cutting) return;
        interrupted=channel;
        if (active && (total || channel!="header")) finish(eot,true); 
        else { active=false; channel="idle"; E.clear_branch(); }
        if (cut_mouth && !mouth.empty()) { // r40d
            cutting=true; cut_at=now_s();
            for (auto &m:mouth) if (m.done<int(m.sent.size())) {
                E.logj("said_cut_wait",m.sent[m.done],m.fields(m.done));
            }
        }
    }
    void receipt(const string &line) {
        auto tab=line.find('\t'), second=line.find('\t',tab+1);
        string op=line.substr(0,tab);
        if (op=="BC" && env_i("PLAYED_BC",0) && mouth.empty() && tab!=string::npos) {
            string s=SayFilter::flat(line.substr(tab+1));
            if (!s.empty()) { commit(start+" to=user"+message,s,"said_bc",eot); E.logj("said_bc",s); }
            return;
        }
        if (mouth.empty() || (op!="DONE" && op!="CUT") || tab==string::npos ||
            (clause && second==string::npos)) { E.logj("played_ignored",line); return; }
        auto &m=mouth.front();
        string id=line.substr(tab+1,second-tab-1);
        string text=SayFilter::flat(line.substr((clause?second:tab)+1));
        int k=m.done;
        if (clause && op=="CUT")
            while (k<int(m.sent.size()) && id!=to_string(m.id)+"."+to_string(k)) ++k;
        if (k>=int(m.sent.size()) || (clause && id!=to_string(m.id)+"."+to_string(k))) {
            E.logj("played_ignored",line); return;
        }
        string expected=SayFilter::flat(m.sent[k]);
        if (op=="DONE") {
            if (expected!=text) { E.logj("said_ext_mismatch",expected,m.fields(k)); return; }
            string part=m.delivered(k,k,m.sent[k]); // r40o
            m.audible=Speech::join(m.audible,part); ++m.done; m.since=now_s();
            acknowledge(m,part,"said",m.done==int(m.sent.size()) && !m.ending.empty()?m.ending:eom);
            E.logj("said_clause",m.sent[k],m.fields(k)); drain();
        } else {
            if (expected.compare(0,text.size(),text)) { E.logj("played_ignored",line); return; }
            if (!cutting) interrupt();
            string part=m.delivered(m.done,k,text); // r40o
            if (!m.audible.empty() || !part.empty()) acknowledge(m,part,"said_cut",eot); 
            E.logj("speak_stopped_ext",text,m.fields(k)+", \"skipped\":"+to_string(k-m.done));
            mouth.pop_front(); drain();
        }
    }
    void timeout() {
        if (mouth.empty()) { cutting=false; return; } // r40c
        if (!cutting && !outstanding()) return;
        if (now_s()-(cutting?cut_at:mouth.front().since)<=20) return;
        E.logj(cutting?"said_cut_timeout":"said_done_timeout","",mouth.front().fields());
        if (!cutting) interrupt();
        else {
            // r40c: a replacement mouth may never ACK the old say. DONE already
            // committed the audible prefix. Close it like CUT with zero extra bytes,
            // leaving intervening events intact. The main loop can now insert/wake.
            for (auto &m:mouth) {
                if (!m.audible.empty()) acknowledge(m,"","said_cut",eot);
                E.logj("said_cut_resolved",m.audible,m.fields());
            }
        }
        mouth.clear(); cutting=false;
    }
    // r40b: advance only for tokens actually decoded, including placement.
    void predict(const vector<int> &ids) {
        bool skip_self=repeated_self && channel=="header" && header==start+" to"; // r40r
        next=E.next_token(ids,branch_pos,((bad>0 || head_sample) && channel=="header") || (body_sample && channel!="header"),skip_self); // r40h; r40l: RT40_BODY_SAMPLE=1 samples block text too (T 0.7, top-k 40): greedy text loops on identical self blocks
        if (head_probe && channel=="header" && header==start+" to") E.probe_header(dir,branch_pos); // r40i: the recipient is chosen right after " to" ("=user" / "=self" are single tokens; "=" leads to commentary or a tool)
        branch_pos+=int(ids.size());
    }
    bool step() {
        if (puppet && !coaching) return false; // r40z: no force, placement or prediction
        if (cutting || waiting_tool) return false; // r40d
        if (resume_own && !coaching) {
            if (!tools.pending.empty()) return false;
            resume_own=false;
            if (!active) begin();
        }
        if (holding()) {
            // Progress and ticks may clear waiting_tool before the final receipt.
            double now=now_s();
            if (!tools.pending.empty() || now-hold_start<coach_hold) return false;
            end_hold("timeout",now);
        }
        if (force_enabled && (!active || (channel=="header" && !total))) {
            poll_force();
            heard_header=false; // r40d: later headers need a new heard insertion
        }
        // Offline scripted speech has no inter-token playback loop.
        if (!active || (!input_clock.enabled && speaking() && outstanding()>=ahead)) return false;
        // r40c: substitute tokens without decoding. Keep normal backpressure,
        // filtering, clause delivery, playback receipts and finish semantics.
        const bool supplied=forcing || coaching;
        if (supplied) {
            if (forced.empty()) { finish(channel=="user"?eot:eom); return true; }
            next=forced.front(); forced.pop_front();
        }
        // r40b: g37 freezes speech through DONE, backpressure and memory updates.
        // The next begin() always places a fresh branch. Non-speech can rebase now.
        if (!supplied && dirty && !speaking()) { // r40c
            vector<int> ids,hide;
            for (auto &m:mouth) hide.insert(hide.end(),m.committed.begin(),m.committed.end());
            for (auto &m:mouth) if (!m.ending.empty() && !m.sent.empty()) {
                auto speech=E.tok(m.header+m.context()+m.ending); // r40o
                ids.insert(ids.end(),speech.begin(),speech.end());
            }
            ids.insert(ids.end(),tail.begin(),tail.end());
            branch_pos=E.place_branch(hide); // r40b
            predict(ids); dirty=false;
        }
        string s=E.piece(next);
        if (!supplied && (s==eom || s==eot)) { finish(s); return true; } // r40c
        tail.push_back(next); ++total;
        if (channel=="header") {
            header+=s;
            if (header.size()>=message.size() && header.compare(header.size()-message.size(),message.size(),message)==0) choose();
        } else {
            body+=s; ++count;
            if (speaking()) feed(false);
        }
        if (supplied) return true; // r40c: the fixture supplies its own terminator.
        if (total>=cap) finish(eom,false,true);
        else predict({next}); // r40b
        return true;
    }
};
} // r40

#ifndef RT40_SELFTEST // r40
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: duo_rt model.gguf dir [budget]\n"); return 1; }
    std::string dir = argv[2];
    if (!input_clock.configure()) {
        fprintf(stderr,"invalid RT40_CLOCK or RT40_CLOCK_START (ISO date and time expected)\n"); return 1;
    }
    const bool offline=input_clock.enabled;
    if (offline && r40::env_i("RT40_PUPPET",0)!=1) {
        fprintf(stderr,"RT40_CLOCK=input requires RT40_PUPPET=1\n"); return 1;
    }
    auto clear_ack=[&] {
        if (offline && unlink((dir+"/tick_done").c_str()) && errno!=ENOENT)
            throw std::runtime_error("cannot clear tick_done");
    };
    clear_ack();
    Engine E; if (argc > 3) E.BUDGET = atoi(argv[3]); if (argc > 4) E.RECENT = atoi(argv[4]); if (argc > 5) E.KEEP = atoi(argv[5]);
    if (argc > 6) { E.CENT = atoi(argv[6]); E.CENT_LIVE = E.CENT; }
    if (argc > 7) E.MASSF = atof(argv[7]);
    if (argc > 8) E.KEEPF = atof(argv[8]);
    if (argc > 9) E.NB = atoi(argv[9]);
    if (argc > 10) E.DROP_THOUGHTS = atoi(argv[10]) != 0;
    if (argc > 11) E.SKIP_PUNCT = atoi(argv[11]) != 0;
    if (argc > 12) E.NOVEL = atoi(argv[12]) != 0;
    if (E.CENT < 0 || (E.CENT == 0 && E.KEEPF > 0) || E.KEEP < 0 || E.RECENT < 0 || E.BUDGET <= 0 || !std::isfinite(E.MASSF) || E.MASSF < 0 || E.MASSF > 1 || !std::isfinite(E.KEEPF) || E.KEEPF < 0 || E.KEEPF > 1 || E.NB < 0 || E.NB > 8) { fprintf(stderr, "bad arguments\n"); return 1; }
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    E.model = llama_model_load_from_file(argv[1], mp); E.vocab = llama_model_get_vocab(E.model);
    if (const char *lb = getenv("LIB")) E.LIB = atoi(lb) != 0;
    if (const char *v = getenv("LIB_CAP")) E.LIB_CAP = atoi(v);
    if (const char *v = getenv("LIB_RESTORE")) E.LIB_RESTORE = atoi(v);
    if (const char *v = getenv("LIB_PAGES")) E.LIB_PAGES = atoi(v);
    if (const char *v = getenv("LIB_MIN")) E.LIB_MIN = atof(v);
    if (const char *v = getenv("LIB_NB")) E.LIB_NB = atoi(v);
    if (const char *v = getenv("LIB_LEVELS")) E.LIB_LEVELS = atoi(v);
    if (const char *v = getenv("LIB_C")) E.LIB_C = atof(v);
    // MEM: the side process's memory replaces prune() and the page library (LIB forced off, so sequence 4 is unused and
    // sequence 3 stays the only scratch: n_seq_max 4 is enough)
    if (const char *md = getenv("MEM")) { E.MEM = true; E.MEMDIR = md; E.LIB = false; E.MEM_LOGC = getenv("LOGC") != nullptr;
        if (const char *v = getenv("SEG")) if (atoi(v) > 0) E.SEG = atoi(v); }
    auto cp = llama_context_default_params(); cp.n_ctx = E.context_cells(); // r40s
    cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = E.LIB ? 5 : 4; cp.n_threads = 8; cp.n_threads_batch = 8;   // seq 3 = scratch for the forgetting marker
    cp.kv_unified = true; cp.swa_full = true; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;   // V not transposed
    if (E.MEM) if (const char *v = getenv("NCTX")) if (atoi(v) > 0) cp.n_ctx = atoi(v);   // MEM: as mem_chat; the memory state grows with the run
    if (E.LIB) { cp.cb_eval = cap_cb; cp.cb_eval_user_data = nullptr; fprintf(stderr, "LIB on: cap %d, restore %d tokens / %d pages, min x%.1f\n", E.LIB_CAP, E.LIB_RESTORE, E.LIB_PAGES, E.LIB_MIN); }
    if (getenv("HID_LAYER")) { // r40f
        if (!hid.configure(dir,llama_model_n_layer(E.model),llama_model_n_embd(E.model))) {
            fprintf(stderr,"invalid HID_LAYER or HID_EVERY_MS\n"); return 1;
        }
        cp.cb_eval=cap_cb;
    }
    E.ctx = llama_init_from_model(E.model, cp);
    
    // as a LoRA (rt/make_unc_lora.py) on top of the official INT4 GGUF, for every decode (trunk, thought, speech)
    {   // g33c: BASE_LORA and / or READER_LORA (the big training's think-and-speak adapter as a llama.cpp LoRA, reader_to_gguf.py; scale READER_LORA_SCALE, default 1). Both go in ONE llama_set_adapters_lora call (a second call would replace the first set).
        std::vector<llama_adapter_lora *> ads; std::vector<float> scs;   // g33c
        if (const char *bl = getenv("BASE_LORA")) {   // g33c
            llama_adapter_lora *ad = llama_adapter_lora_init(E.model, bl);
            if (!ad) { fprintf(stderr, "could not load BASE_LORA %s\n", bl); return 1; }
            ads.push_back(ad); scs.push_back(1.0f); fprintf(stderr, "BASE_LORA loaded: %s\n", bl);   // g33c
        }
        if (const char *rl = getenv("READER_LORA")) {   // g33c
            llama_adapter_lora *ad = llama_adapter_lora_init(E.model, rl);   // g33c
            if (!ad) { fprintf(stderr, "could not load READER_LORA %s\n", rl); return 1; }   // g33c
            float sc = getenv("READER_LORA_SCALE") ? (float)atof(getenv("READER_LORA_SCALE")) : 1.0f; ads.push_back(ad); scs.push_back(sc); fprintf(stderr, "READER_LORA loaded: %s scale %.2f\n", rl, sc);   // g33c
        }
        if (!ads.empty() && llama_set_adapters_lora(E.ctx, ads.data(), ads.size(), scs.data()) != 0) { fprintf(stderr, "could not set the LoRA adapters\n"); return 1; }   // g33c
    }
    
    // g34:   VEC\theard\t<stamp or empty>\t<raw float32 file>\t<n>   the user's speech as n vectors: a heard line in every respect
    // g34:   VEC\tsight\t<stamp or empty>\t<raw float32 file>\t<n>   an image-like perception as n vectors
    // g34:   IMG\t<stamp or empty>\t<image path>                      an image file, encoded by mtmd (needs MMPROJ=<mmproj.gguf>)
    // g34: Vectors are already in the model's input-embedding space (n * n_embd little-endian float32). Sights (VEC sight
    // g34: and IMG together): only the newest PERCEPT_KEEP stay in the trunk, and they wake the stream by default.
    const bool PERCEPT = getenv("PERCEPT") && atoi(getenv("PERCEPT")) != 0;   // g34
    const int PERCEPT_KEEP = getenv("PERCEPT_KEEP") ? std::max(1, atoi(getenv("PERCEPT_KEEP"))) : 1;   // g34
    const bool PERCEPT_THINK = !getenv("PERCEPT_THINK") || atoi(getenv("PERCEPT_THINK")) != 0;   // g34: r40: 0 disables wake from idle for sight
    const std::string PERCEPT_PREFIX = getenv("PERCEPT_PREFIX") ? getenv("PERCEPT_PREFIX") : "(Current view)";   // g34: text before a sight, so it is not read as the user speaking
    // g39k: VEC sight may append two tab-separated fields: low_path, low_n.
    if (PERCEPT && !E.percept_config(offline || r40::seconds_env("TICK_S",0)>0)) {
        fprintf(stderr, "PERCEPT: need native image_start/end tokens, FULL_S >= 0 and SHARE in [0,1]\n");
        return 1;
    }
    mtmd_context *mctx = nullptr;   // g34
    if (PERCEPT) fprintf(stderr, "PERCEPT on: VEC lines with n_embd %d, sights kept %d\n", (int)llama_model_n_embd(E.model), PERCEPT_KEEP);   // g34
    if (const char *mm = PERCEPT ? getenv("MMPROJ") : nullptr) if (*mm) {   // g34: IMG lines need the projector; without MMPROJ only VEC lines are taken
        mtmd_context_params vp = mtmd_context_params_default(); vp.use_gpu = true; vp.n_threads = 8; vp.print_timings = false;   // g34
        if (const char *v = getenv("IMG_MAX_TOKENS")) vp.image_max_tokens = atoi(v);   // g34: default from the mmproj (1024)
        mctx = mtmd_init_from_file(mm, E.model, vp);   // g34
        if (!mctx || !mtmd_support_vision(mctx)) { fprintf(stderr, "PERCEPT: could not load MMPROJ %s\n", mm); return 1; }   // g34
        if (mtmd_decode_use_mrope(mctx)) { fprintf(stderr, "PERCEPT: M-RoPE model, image positions would not match the trunk bookkeeping\n"); return 1; }   // g34
        fprintf(stderr, "PERCEPT IMG on: %s, image marker %s\n", mm, mtmd_default_marker());   // g34
    }   // g34
    E.batch = llama_batch_init(512, 0, 3);
    E.log = fopen((dir + "/events.jsonl").c_str(), "a");
    if (!E.log) throw std::runtime_error("cannot append events.jsonl"); // r40

    // r40: SYS_FILE is plain prompt text. Keep the native system envelope.
    std::string sys="<|begin_of_text|><|start|>system<|message|>";
    if (const char *path=getenv("SYS_FILE")) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot read SYS_FILE");
        std::string prompt_text(std::istreambuf_iterator<char>(f),{});
        prompt_text.erase(prompt_text.find_last_not_of(" \t\r\n")+1);
        // r40: tolerate a file already wrapped as one native system message.
        if (prompt_text.rfind(sys,0)==0 && prompt_text.size()>=sys.size()+r40::eot.size() &&
            prompt_text.compare(prompt_text.size()-r40::eot.size(),r40::eot.size(),r40::eot)==0)
            prompt_text=prompt_text.substr(sys.size(),prompt_text.size()-sys.size()-r40::eot.size());
        sys+=prompt_text+"\n\n";
    }
    g39::Tools tools;
    sys=tools.system_prompt(sys)+"<|eot|>";
    // r40e: SYS_FULL = the whole native system message as the training compiler renders it
    // (full.txt: preamble, prompt_text, tool defs, strength, recipients). TOOLS_SYS
    // still supplies the tool names; its definitions must appear in SYS_FULL unchanged.
    if (const char *full=getenv("SYS_FULL")) {
        std::ifstream f(full);
        if (!f) throw std::runtime_error("cannot read SYS_FULL");
        std::string s(std::istreambuf_iterator<char>(f),{});
        std::ifstream d(getenv("TOOLS_SYS")?getenv("TOOLS_SYS"):"");
        std::string defs(std::istreambuf_iterator<char>(d),{}); defs.erase(defs.find_last_not_of(" \r\t\n")+1);
        if (s.rfind("<|begin_of_text|><|start|>system<|message|>",0)!=0 || s.size()<7 || s.compare(s.size()-7,7,"<|eot|>")!=0 ||
            (tools.enabled() && s.find(defs)==std::string::npos))
            throw std::runtime_error("SYS_FULL is not a native system message with the TOOLS_SYS definitions");
        sys=s;
    }
    auto st = E.tok(sys); E.decode_seq(st, 0, 0, false); E.trunk_end = (int)st.size(); E.sys_end = E.trunk_end; E.trunk_tok = st;
    const double tick_ready=now_s(); // r40j
    E.logj("ready", "system prompt " + std::to_string(st.size()) + " tokens");
    // MEM: the side process was trained with ONE system prompt (MEM/sys.txt). The trunk keeps the engine's own prompt;
    // the ids of sys.txt are only decoded on the scratch sequence for the placeholder step. A difference is logged.
    if (E.MEM) {
        { std::ifstream f(E.MEMDIR + "/sys.txt"); int x; while (f >> x) E.mem_sys.push_back(x); }
        bool bad = false; for (auto t : E.mem_sys) if (t < 0 || t >= llama_vocab_n_tokens(E.vocab)) bad = true;
        if (E.mem_sys.empty() || bad) E.mem_off(E.mem_sys.empty() ? "no " + E.MEMDIR + "/sys.txt (side process not ready)" : "token ids of " + E.MEMDIR + "/sys.txt are outside the vocabulary");
        else {
            if (E.mem_sys != st) { size_t d = 0; while (d < st.size() && d < E.mem_sys.size() && st[d] == E.mem_sys[d]) d++;
                E.logj("memory_warning", "the engine's system prompt (" + std::to_string(st.size()) + " tokens) differs from MEM/sys.txt (" + std::to_string(E.mem_sys.size()) + " tokens), first at token " + std::to_string(d)); }
            E.logj("memory_mode", "MEM " + E.MEMDIR + ", SEG " + std::to_string(E.SEG) + ", RECENT " + std::to_string(E.RECENT) + ", LOGC " + std::to_string((int)E.MEM_LOGC) + ", n_ctx " + std::to_string(cp.n_ctx));
        }
    }
    auto mem = llama_get_memory(E.ctx);
    const bool STAMP_RULE = (getenv("STAMP_RULE") && atoi(getenv("STAMP_RULE")) != 0); // g38:
    const time_t stamp_wall0 = offline ? input_clock.epoch : time(nullptr); const long long stamp_t0 = getenv("STAMP_T0") ? atoll(getenv("STAMP_T0")) : 0;
    auto stamp_clock = [&]() -> time_t { if (offline) return input_clock.calendar(); time_t w = time(nullptr); return stamp_t0 > 0 ? (time_t)(stamp_t0 + (long long)(w - stamp_wall0)) : w; };
    bool stamp_have = false, stamp_ext = false; time_t stamp_last = 0; int stamp_day = -1; std::string stamp_tz; // r40
    // returns what goes in front of the line in the trunk ("" or "<stamp> "); bare = the line without a stamp it brought itself
    auto stamp_for = [&](const std::string &h, std::string &bare) -> std::string {
        bare = h;
        size_t e = h.find("] ");
        if (h.size() > 7 && h[0] == '[' && e != std::string::npos && e <= 40) {
            std::vector<std::string> w; { std::string in = h.substr(1, e - 1), c; for (char ch : in) { if (ch == ' ') { w.push_back(c); c.clear(); } else c += ch; } w.push_back(c); }
            const bool sh = w.size() == 1 && g32_hm(w[0]), fu = w.size() == 4 && w[0].size() == 10 && w[0][4] == '-' && w[0][7] == '-' && g32_hm(w[1]);
            if (sh || fu) { stamp_ext = true; bare = h.substr(e + 2); return ""; }
        }
        if (stamp_ext) return "";
        if (h.rfind("(Day ", 0) == 0 && h.size() >= 6 && h.back() == ')') return "";
        time_t t = stamp_clock(); struct tm lt; localtime_r(&t, &lt); const int day = lt.tm_year * 1000 + lt.tm_yday; const std::string z = g32_tz(lt); std::string st;
        if (!stamp_have || day != stamp_day || z != stamp_tz) st = g32_full(t);
        else if (difftime(t, stamp_last) >= 300) st = g32_short(t);
        if (!st.empty()) { stamp_have = true; stamp_last = t; stamp_day = day; stamp_tz = z; st += " "; }
        return st;
    };
    struct PVec { bool img; std::string stamp, path; int n; std::vector<float> v; Engine::Low low; std::string who="user"; bool glance=false; }; // r40k
    size_t percept_lines = 0, vec_serial = 0; std::vector<PVec> pending_percept; std::map<std::string, PVec> vec_wait;   // g34
    llama_token IMG_PH = 0; if (PERCEPT) { auto v = E.tok("<|image|>"); if (!v.empty()) IMG_PH = v[0]; }   // g34: placeholder id for trunk_tok, never decoded
    auto load_vec = [&](auto &p) { return r40::read_vec(p,llama_model_n_embd(E.model)); }; // r40k
    // g34 (PERCEPT): one image file as one message on the trunk (seq 0 only), through mtmd. Image tokens take one position
    // g34: each (checked before decoding), so trunk_end / trunk_tok / the event span count them like text.
    // g34: Any failure: log percept_error, remove whatever was decoded past trunk_end, go on without the image.
    const std::string tick_prefix=r40::tick_sight_prefix(); // r40q
    auto commit_image = [&](const std::string &st, const std::string &path, bool fragment=false, bool tick=false) -> bool {   // r40j
        const double t0 = now_s(); std::string err; std::vector<llama_token> all; int hdr = -1, n_img = 0; llama_pos np = E.trunk_end;   // g34
        mtmd_bitmap *bmp = mtmd_helper_bitmap_init_from_file(mctx, path.c_str(), false, mtmd_helper_init_opt_default()).bitmap;   // g34: form quoted in the patch note; older mtmd-helper.h: mtmd_helper_bitmap_init_from_file(mctx, path.c_str())
        if (!bmp) { E.logj("percept_error", "cannot read image", ", \"path\": \"" + jesc(path) + "\""); return false; }   // g34
        const std::string txt = (fragment?"":r40::user_header) + st + (tick?tick_prefix:PERCEPT_PREFIX) + mtmd_default_marker() + (fragment?"":"<|eot|>");   // g34: header as a heard line; mtmd puts the image where the marker is
        mtmd_input_text in{}; in.text = txt.c_str(); in.add_special = false; in.parse_special = true;   // g34: no BOS; the header / eot are special tokens. If the struct has a length field, set it to txt.size() here
        mtmd_input_chunks *ch = mtmd_input_chunks_init(); const mtmd_bitmap *bp[1] = {bmp};   // g34
        if (mtmd_tokenize(mctx, ch, &in, bp, 1) != 0) err = "tokenize failed";   // g34
        for (size_t i = 0; err.empty() && i < mtmd_input_chunks_size(ch); i++) {   // g34: bookkeeping ids: text chunks as they are, the image chunk as placeholders
            const mtmd_input_chunk *c = mtmd_input_chunks_get(ch, i);   // g34
            if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) { size_t n = 0; const llama_token *t = mtmd_input_chunk_get_tokens_text(c, &n); all.insert(all.end(), t, t + n); if (hdr < 0) hdr = (int)all.size(); }   // g34
            else { const int n = (int)mtmd_input_chunk_get_n_tokens(c); n_img += n; all.insert(all.end(), n, IMG_PH); }   // g34
        }   // g34
        if (err.empty() && n_img == 0) err = "no image tokens";   // g34
        if (err.empty() && (int)mtmd_helper_get_n_pos(ch) != (int)all.size()) err = "positions " + std::to_string((int)mtmd_helper_get_n_pos(ch)) + " != tokens " + std::to_string(all.size());   // g34: checked before anything is decoded
        if (err.empty() && !hid.outputs.empty()) hid.begin(); // r40f
        if (err.empty() && mtmd_helper_eval_chunks(mctx, E.ctx, ch, E.trunk_end, 0, 512, hid.last_layer, &np) != 0) err = "encode / decode failed"; // r40f
        if (err.empty() && (int)np - E.trunk_end != (int)all.size()) err = "decoded " + std::to_string((int)np - E.trunk_end) + " positions, expected " + std::to_string(all.size());   // g34
        if (hid.active) { // r40f: mtmd ends in a text chunk containing eot
            if (err.empty()) { hid.finish(0,np-1,"image",now_s()); hid.tick(E,now_s()); }
            else hid.active=false;
        }
        mtmd_input_chunks_free(ch); mtmd_bitmap_free(bmp);   // g34
        if (!err.empty()) { llama_memory_seq_rm(mem, 0, E.trunk_end, -1); E.logj("percept_error", err, ", \"path\": \"" + jesc(path) + "\""); return false; }   // g34: the trunk is as it was before
        E.events.push_back({E.trunk_end, E.trunk_end + std::max(hdr, 0), E.trunk_end + (int)all.size(), "image"}); E.heard_idx_of_ev.push_back(-1);   // g34: kind "image": prune() never picks it, live_tokens() counts end - start
        E.trunk_end += (int)all.size(); E.trunk_tok.insert(E.trunk_tok.end(), all.begin(), all.end());   // g34
        E.logj("percept_img", path, ", \"stamp\": \"" + jesc(st) + "\", \"n_tokens\": " + std::to_string(n_img) + ", \"n_msg\": " + std::to_string(all.size()) + ", \"ms\": " + std::to_string((int)((now_s() - t0) * 1000)));   // g34
        return true;   // g34
    };   // g34
    // g34: the stamp in front of a perception message, by the rule for heard lines: empty field = the engine's own rule; a
    // g34: stamp the feeder brought is kept as it came and read into the stamp state (after it the engine adds none, as for inbox lines)
    auto percept_stamp = [&](const std::string &field, const std::string &lead) -> std::string {   // g34
        std::string bare, st; if (STAMP_RULE) { if (field.empty()) st = stamp_for(lead, bare); else stamp_for(field + " " + lead, bare); }   // g34
        return field.empty() ? st : field + " ";   // g34
    };   // g34
    size_t inbox_lines = 0;
    std::vector<std::string> pending_heard;
    // r40: hold incoming messages until the mouth has settled the interrupted prefix.
    // Snapshot bookkeeping only. The model, batch and context handles stay owned by main.
    const Engine startup=E;
    const auto startup_tools=tools;
    const auto startup_hidden=hid;
    std::optional<r40::Stream<Engine>> session;
    session.emplace(E,tools,dir,&hid);
    auto &initial=*session;
    E.logj("puppet_mode","",initial.puppet?", \"on\":true, \"initial\":true":", \"on\":false, \"initial\":true");   
    initial.ready=tick_ready;
    const bool batching=initial.period>0; // r40k: keep queues intact while busy
    bool speech_pending=false;
    size_t played_lines=0;
    std::string update;
    bool tool_ready=false, final=false, inserting=false, resume=false;
    std::streamoff inbox_offset=0,percept_offset=0;
    bool external_history=false;
    auto reset=[&] {
        clear_ack();
        input_clock.reset();
        external_history |= !E.mem_holes.empty();
        if (E.MEM_LOGC && !E.posbias.empty()) {
            std::fill(E.posbias.begin(),E.posbias.end(),0.f);
            llama_mem_set_pos_bias(E.posbias.data(),int(E.posbias.size()));
        }
        g_cap={}; hid=startup_hidden; E=startup; tools=startup_tools;
        for (const auto &out:hid.outputs)
            if (unlink(out.path.c_str()) && errno!=ENOENT)
                throw std::runtime_error("cannot clear hidden snapshot");
        llama_memory_clear(mem,true);
        E.decode_seq(st,0,0,false);
        // The external worker has no reset protocol. Never import an old segment 0.
        if (external_history && E.MEM) E.mem_off("reset after external MEM handover");
        session.emplace(E,tools,dir,&hid);
        session->ready=now_s();
        std::ifstream force(dir+"/force.jsonl",std::ios::ate|std::ios::binary);
        if (force) session->force_offset=force.tellg();
        stamp_have=stamp_ext=false; stamp_last=0; stamp_day=-1; stamp_tz.clear();
        vec_serial=0; pending_heard.clear(); pending_percept.clear(); vec_wait.clear();
        speech_pending=tool_ready=final=inserting=resume=false; update.clear();
        played_lines=0;
        std::ifstream played(dir+"/played.txt"); std::string row;
        while (std::getline(played,row) && !played.eof()) ++played_lines;
        E.logj("reset","",", \"pos\":"+std::to_string(E.trunk_end-1));
    };
#ifdef __linux__
    // Block only on starvation. A prefilled file never waits between beats.
    int wake=offline?inotify_init1(IN_NONBLOCK|IN_CLOEXEC):-1;
    if (wake>=0 && inotify_add_watch(wake,dir.c_str(),IN_MODIFY|IN_CREATE|IN_MOVED_TO)<0) {
        close(wake); wake=-1;
    }
#endif
    while (!file_exists(dir+"/stop")) {
        bool tick=false;
        size_t old_h=pending_heard.size(); // r40k
        {
            std::ifstream f(dir+"/inbox.txt");
            if (offline) f.seekg(inbox_offset);
            std::string line; size_t n=0;
            while (std::getline(f,line) && !f.eof()) { // r40k
                if (offline) inbox_offset=f.tellg();
                else if (n++<inbox_lines) continue;
                if (batching && !line.empty() && line.back()=='\r') line.pop_back();
                if (line.empty()) continue;
                if (input_clock.advance(line)) { tick=true; break; }
                if (line.find("reset")!=std::string::npos || line.find("\\u")!=std::string::npos) {
                    auto j=g39::Ordered::parse(line,nullptr,false);
                    if (j.is_object() && j["who"]=="control" && j["op"]=="reset") {
                        reset(); old_h=0; continue;
                    }
                }
                session->inbox(line,pending_heard,speech_pending);
            }
            inbox_lines=n;
        }
        auto &stream=*session;
        if (PERCEPT || offline) {   // g34: new complete lines of percept.txt
            std::ifstream f(dir + "/percept.txt"); std::string line; size_t n = 0;   // g34
            if (offline) f.seekg(percept_offset);
            while (std::getline(f, line)) {   // g34
                if (f.eof()) break;
                if (offline) percept_offset=f.tellg();
                else if (n++ < percept_lines) continue;   // g34: as played.txt: a last line without a newline is not consumed yet
                if (!line.empty() && line.back() == '\r') line.pop_back(); if (line.empty()) continue;   // g34
                if (offline && tick && line.rfind("TICK\t",0)==0)
                    throw std::runtime_error("use only one TICK source");
                if (input_clock.advance(line)) { tick=true; break; }
                if (!PERCEPT) { E.logj("percept_error","VEC/IMG requires PERCEPT=1"); continue; }
                const auto w=r40::percept_fields(line); // r40k
                if (w[0] == "IMG" && w.size() >= 3 && !w[2].empty()) {
                    r40::queue_visual(pending_percept,PVec{true,w[1],w[2],0,{}},batching); // r40k
                    if (batching) ++stream.arrivals;
                }
                // r40k: VEC glance, stamp, f32 path, n. No K16 tier or speaker.
                else if (w[0]=="VEC" && w.size()>=5 && (w[1]=="heard" || w[1]=="sight" ||
                         r40::glance_row(w,batching))) {
                    if (w[1]=="glance" && E.image_start<0) {
                        E.logj("percept_error","glance needs native image boundaries"); continue;
                    }
                    PVec p{false, w[2], w[3], atoi(w[4].c_str()), {}}; const std::string err = load_vec(p);   // g34
                    if (!err.empty()) E.logj("percept_error", err, ", \"path\": \"" + jesc(w[3]) + "\"");   // g34: a bad file never reaches the turn logic
                    else if (w[1] != "heard") { // r40k
                        p.glance=w[1]=="glance";
                        if (!p.glance && E.percept_tier && w.size() > 5) {
                            if (w.size() != 7) { E.logj("percept_error", "expected low path and n2"); continue; }
                            p.low.path = w[5]; p.low.n = atoi(w[6].c_str());
                            const auto problem = p.low.n >= p.n ? "n2 must be smaller than n" : load_vec(p.low);
                            if (!problem.empty()) { E.logj("percept_error", problem, ", \"path\": \"" + jesc(w[5]) + "\""); continue; }
                        }
                        r40::queue_visual(pending_percept,std::move(p),batching); // r40k
                        if (batching) ++stream.arrivals;
                    }
                    else { // g39l column six belongs to the speaker only on heard rows
                        if (w.size()>5 && !w[5].empty()) p.who=w[5];
                        if (batching && p.who!="game") speech_pending=true; // r40k
                        const std::string key = "\x01VEC" + std::to_string(vec_serial++); vec_wait[key] = std::move(p); pending_heard.push_back(key);
                    }
                } else E.logj(w[0] == "VEC" ? "percept_error" : "percept_ignored", w[0] == "VEC" ? "bad VEC line (VEC, heard|sight|glance, stamp, path, n): " + line : line);   // g34
            }   // g34
            percept_lines = n;   // g34
        }
        if (stream.period) stream.arrivals+=pending_heard.size()-old_h; // r40k
        if (offline && !tick) {
#ifdef __linux__
            if (wake>=0) {
                pollfd fd{wake,POLLIN,0};
                if (poll(&fd,1,100)>0) {
                    char events[8192];
                    while (read(wake,events,sizeof events)>0) {}
                }
                continue;
            }
#endif
            std::this_thread::yield();
            continue;
        }
        if (PERCEPT && !batching) {
            if (E.percept_tier) { // g39k: paired frames never consume legacy KEEP slots
                int excess = (int)std::count_if(pending_percept.begin(), pending_percept.end(),
                    [](const PVec &p){ return !p.low.n; }) - PERCEPT_KEEP;
                if (excess > 0) {
                    E.logj("percept_skipped", std::to_string(excess) + " older unread sights");
                    pending_percept.erase(std::remove_if(pending_percept.begin(), pending_percept.end(),
                        [&](const PVec &p){ return !p.low.n && excess-- > 0; }), pending_percept.end());
                }
            } else if ((int)pending_percept.size() > PERCEPT_KEEP) { E.logj("percept_skipped", std::to_string(pending_percept.size() - PERCEPT_KEEP) + " older unread sights"); pending_percept.erase(pending_percept.begin(), pending_percept.end() - PERCEPT_KEEP); }   // g34: they would be dropped at once anyway; heard vectors are never skipped
        }   // g34

        if (!tool_ready && !tools.pending.empty()) {
            double now=now_s();
            tools.collect(dir,now);
            final=tools.poll(dir,now,update);
            tool_ready=final || tools.progress(now,update);
        }
        // r40j: a mixed message has separate KV spans for independently
        // evictable images. Only the outer frame owns the role and terminator.
        const bool inner_ready=stream.inner_ready() && !inserting && !tool_ready;
        // Include queued game lines even before the next scheduled beat.
        if (batching && stream.due(now_s(),!inserting && !tool_ready,
                                   speech_pending || (inner_ready && !pending_heard.empty()))) {
            stream.assemble_tick(pending_heard,pending_percept,vec_wait,tick_prefix,IMG_PH,
                PERCEPT_KEEP,stamp_clock(),[&](const auto &lead,const auto &path,bool mixed) {
                    if (mctx) return commit_image(lead,path,mixed,true);
                    E.logj("percept_error","IMG line but no MMPROJ loaded",", \"path\": \""+jesc(path)+"\"");
                    return false;
                });
            speech_pending=false; pending_heard.clear(); pending_percept.clear(); vec_wait.clear();
        }
        if (!inserting && (tool_ready || (!batching && (!pending_heard.empty() || !pending_percept.empty())))) {
            resume=stream.active;
            inserting=stream.prepare_input(!batching && !pending_heard.empty()); // r40k
        }
        if (stream.played) {
            std::ifstream f(dir+"/played.txt");
            std::string line; size_t n=0;
            while (std::getline(f,line) && !f.eof()) {
                if (n++<played_lines) continue;
                if (!line.empty() && line.back()=='\r') line.pop_back();
                stream.receipt(line);
            }
            played_lines=n;
            stream.timeout();
        }
        if (inserting && !stream.cutting) {
            if (!batching && !pending_heard.empty()) {
                E.unrestore_all();
                for (auto &h : pending_heard) {
                    if (PERCEPT && !h.empty() && h[0] == '\x01') {   // g34: heard as vectors: same commit, same turn logic; the body is the stamp + n vectors
                        auto it = vec_wait.find(h); if (it == vec_wait.end()) continue;   // g34
                        PVec &p = it->second; const double t0 = now_s(); const std::string st = percept_stamp(p.stamp, ""), ex = ", \"vec\": \"" + jesc(p.path) + "\", \"n\": " + std::to_string(p.n) + ", \"stamp\": \"" + jesc(st) + "\"";   // g34
                        const g39::Heard voice{"",p.who}; // g39l
                        if (E.commit("<|start|>user<|message|>", st+voice.prefix(), "heard", &p.v, p.n, p.path, IMG_PH)) {   // g34
                            E.logj("heard", "", ex+voice.fields()); E.logj("percept_vec", p.path, ", \"vkind\": \"heard\"" + ex + ", \"ms\": " + std::to_string((int)((now_s() - t0) * 1000)));   // g34: "heard" with an empty text so log readers see the turn
                            stream.heard_committed(voice.who=="user");
                        } else E.logj("percept_error", "vector decode failed", ex);   // g34
                        vec_wait.erase(it); continue;   // g34
                    }   // g34
                    // g39l An external stamp stays ahead of the speaker tag.
                    const auto line=g39::inbox_line(h);
                    std::string bare=line.text, st;
                    if (STAMP_RULE) st=stamp_for(line.text,bare);
                    E.commit("<|start|>user<|message|>",line.body(st,bare),"heard");
                    E.logj("heard",line.text,(STAMP_RULE ? ", \"stamp\": \""+jesc(st)+"\"" : std::string())+line.fields());
                    stream.heard_committed(line.who=="user");
                }

                pending_heard.clear();
                E.prune(); E.lib_select();
            }
            if (!batching && !pending_percept.empty()) { // r40k
                bool any = false;   // g34
                for (auto &p : pending_percept) {   // g34
                    const double t0 = now_s(); const std::string st = percept_stamp(p.stamp, PERCEPT_PREFIX), ex = ", \"path\": \"" + jesc(p.path) + "\"";   // g34
                    if (p.img) { // g39k
                        if (!mctx) { E.logj("percept_error", "IMG line but no MMPROJ loaded", ex); continue; }
                        if (!commit_image(st, p.path)) continue;
                        any = true;
                    } else { // g39m: one prefix, one contiguous embedding batch (K2 then K16), one suffix
                        if (p.low.n) p.low.v.insert(p.low.v.end(), p.v.begin(), p.v.end());
                        const auto &vectors = p.low.n ? p.low.v : p.v;
                        if (!E.commit("<|start|>user<|message|>", st + PERCEPT_PREFIX, "image", &vectors,
                                      p.low.n + p.n, p.path, IMG_PH, "<|eot|>", p.low.n)) {
                            E.logj("percept_error", "vector decode failed", ex); continue;
                        }
                        any = true; E.logj("percept_vec", p.path, ", \"vkind\": \"sight\", \"stamp\": \"" + jesc(st) + "\", \"n\": " + std::to_string(p.n) + ", \"ms\": " + std::to_string((int)((now_s() - t0) * 1000)));   // g34
                    }
                    stream.inserted("percept",stream.period || PERCEPT_THINK || resume); // r40j
                    if (E.percept_tier) { // g39k: bound even a multi-frame backlog
                        E.sights.emplace((int)E.events.size()-1, Engine::Sight{now_s(), st}); // g39m
                        E.maintain_sights(now_s(), PERCEPT_KEEP);
                    }
                }   // g34
                pending_percept.clear();   // g34
                if (any) {
                    if (!E.percept_tier) E.percept_evict(PERCEPT_KEEP); // g39k
                }

                E.prune();
            }
            if (tool_ready) {
                stream.tool_input(update,final);
                tool_ready=false;
            }
            if (resume && stream.idle()) stream.begin(); // r40x: final may have issued the next call
            inserting=false;
        }
        stream.flush_inner(inner_ready); // r40v: after inputs, before step()
        if (offline) while (stream.coaching && stream.step()) {} // forced bytes only
        if (!stream.expiry.empty()) stream.expire(now_s()); // r40j
        if (E.percept_tier && E.maintain_sights(now_s(),PERCEPT_KEEP)) stream.dirty=true;
        if (E.MEM) {
            if (E.mem_poll()) stream.dirty=true;
            if (E.MEM && !E.mem_pending && E.mem_handover()) stream.dirty=true;
        }
        if (offline) {
            hid.acknowledge(E,dir,E.trunk_end-1);
            continue;
        }
        if (hid.dirty) hid.tick(E,now_s()); // r40f: drain pending snapshot even while idle
        const bool decoding=batching && stream.active; // r40k: the final decode may itself cross a deadline
        if (!stream.step()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (decoding && stream.idle()) stream.due(now_s(),false);
    }
#ifdef __linux__
    if (wake>=0) close(wake);
#endif
    if (mctx) mtmd_free(mctx);   // g34
    llama_batch_free(E.batch); llama_free(E.ctx); llama_model_free(E.model); llama_backend_free();
    return 0;
}
#endif
