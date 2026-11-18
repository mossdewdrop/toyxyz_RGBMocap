// Minimal JSON for the server: parse and print, no dependencies.
//
// The HTTP API and the project manifests only need objects, arrays, strings,
// numbers, booleans and null. A compact implementation keeps the source tree free
// of third-party headers while still rejecting malformed input with a position.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace jsonlite {

class Value {
public:
    enum class Kind { Null, Bool, Number, String, Array, Object, Integer };

    Value() = default;
    Value(bool value) : kind_(Kind::Bool), boolean_(value) {}
    Value(double value) : kind_(Kind::Number), number_(value) {}
    Value(int value) : kind_(Kind::Integer), integer_(value) {}
    // Receipts carry nanosecond stamps, which a double cannot hold exactly.
    Value(int64_t value) : kind_(Kind::Integer), integer_(value) {}
#ifndef _WIN32
    // int64_t is `long` here, so a `long long` would be ambiguous between the int
    // and the int64_t constructor without its own overload.
    Value(long long value) : kind_(Kind::Integer), integer_(static_cast<int64_t>(value)) {}
#endif
    Value(const char* value) : kind_(Kind::String), text_(value) {}
    Value(std::string value) : kind_(Kind::String), text_(std::move(value)) {}

    static Value array() { Value value; value.kind_ = Kind::Array; return value; }
    static Value object() { Value value; value.kind_ = Kind::Object; return value; }

    Kind kind() const { return kind_; }
    bool is_null() const { return kind_ == Kind::Null; }
    bool is_bool() const { return kind_ == Kind::Bool; }
    bool is_number() const { return kind_ == Kind::Number || kind_ == Kind::Integer; }
    bool is_integer() const { return kind_ == Kind::Integer; }
    bool is_string() const { return kind_ == Kind::String; }
    bool is_array() const { return kind_ == Kind::Array; }
    bool is_object() const { return kind_ == Kind::Object; }

    bool boolean(bool fallback = false) const { return is_bool() ? boolean_ : fallback; }
    double number(double fallback = 0.0) const {
        if (kind_ == Kind::Integer) return static_cast<double>(integer_);
        return kind_ == Kind::Number ? number_ : fallback;
    }
    int integer(int fallback = 0) const {
        if (kind_ == Kind::Integer) return static_cast<int>(integer_);
        return kind_ == Kind::Number ? static_cast<int>(number_) : fallback;
    }
    int64_t integer64(int64_t fallback = 0) const {
        if (kind_ == Kind::Integer) return integer_;
        return kind_ == Kind::Number ? static_cast<int64_t>(number_) : fallback;
    }
    const std::string& text() const { return text_; }

    // Objects.
    void set(const std::string& key, Value value) {
        kind_ = Kind::Object;
        members_[key] = std::move(value);
    }
    const Value* find(const std::string& key) const {
        if (!is_object()) return nullptr;
        auto item = members_.find(key);
        return item == members_.end() ? nullptr : &item->second;
    }
    const std::map<std::string, Value>& members() const { return members_; }

    // Arrays.
    void push(Value value) {
        kind_ = Kind::Array;
        items_.push_back(std::move(value));
    }
    const std::vector<Value>& items() const { return items_; }
    size_t size() const { return is_array() ? items_.size() : members_.size(); }

    std::string dump() const {
        std::string out;
        write(out);
        return out;
    }

    static bool parse(const std::string& text, Value& out, std::string& error);

private:
    void write(std::string& out) const;
    static void write_string(std::string& out, const std::string& text);

    Kind kind_ = Kind::Null;
    bool boolean_ = false;
    double number_ = 0.0;
    int64_t integer_ = 0;
    std::string text_;
    std::vector<Value> items_;
    std::map<std::string, Value> members_;
};

namespace detail {

struct Parser {
    const std::string& text;
    size_t position = 0;
    std::string error;

    explicit Parser(const std::string& value) : text(value) {}

    void skip() {
        while (position < text.size() && (text[position] == ' ' || text[position] == '\t' ||
                                          text[position] == '\n' || text[position] == '\r'))
            ++position;
    }

    bool fail(const std::string& reason) {
        if (error.empty())
            error = reason + " at offset " + std::to_string(position);
        return false;
    }

    bool parse_value(Value& out);
    bool parse_string(std::string& out);
    bool parse_number(Value& out);
};

inline bool Parser::parse_string(std::string& out) {
    if (position >= text.size() || text[position] != '"') return fail("expected string");
    ++position;
    out.clear();
    while (position < text.size()) {
        const char character = text[position++];
        if (character == '"') return true;
        if (character != '\\') {
            out.push_back(character);
            continue;
        }
        if (position >= text.size()) return fail("truncated escape");
        const char escape = text[position++];
        switch (escape) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (position + 4 > text.size()) return fail("truncated unicode escape");
                unsigned code = 0;
                for (int index = 0; index < 4; ++index) {
                    const char digit = text[position++];
                    code <<= 4;
                    if (digit >= '0' && digit <= '9') code |= digit - '0';
                    else if (digit >= 'a' && digit <= 'f') code |= digit - 'a' + 10;
                    else if (digit >= 'A' && digit <= 'F') code |= digit - 'A' + 10;
                    else return fail("bad unicode escape");
                }
                // Only the BMP subset that UTF-8 can encode in up to three bytes.
                if (code < 0x80) {
                    out.push_back(static_cast<char>(code));
                } else if (code < 0x800) {
                    out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                } else {
                    out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                    out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                }
                break;
            }
            default: return fail("unknown escape");
        }
    }
    return fail("unterminated string");
}

inline bool Parser::parse_number(Value& out) {
    const size_t start = position;
    if (position < text.size() && (text[position] == '-' || text[position] == '+')) ++position;
    while (position < text.size() &&
           ((text[position] >= '0' && text[position] <= '9') || text[position] == '.' ||
            text[position] == 'e' || text[position] == 'E' || text[position] == '-' ||
            text[position] == '+'))
        ++position;
    if (start == position) return fail("expected number");
    const std::string literal = text.substr(start, position - start);
    // Nanosecond stamps are 19 digits, so the width check cannot be stricter.
    const bool integral =
        literal.find_first_of(".eE") == std::string::npos && literal.size() <= 19;
    if (integral) {
        try {
            int64_t value = 0;
            size_t used = 0;
            value = std::stoll(literal, &used);
            if (used == literal.size()) {
                out = Value(value);
                return true;
            }
        } catch (const std::exception&) {
        }
    }
    try {
        out = Value(std::stod(literal));
    } catch (const std::exception&) {
        return fail("bad number");
    }
    return true;
}

inline bool Parser::parse_value(Value& out) {
    skip();
    if (position >= text.size()) return fail("unexpected end");
    const char character = text[position];
    if (character == '{') {
        ++position;
        out = Value::object();
        skip();
        if (position < text.size() && text[position] == '}') {
            ++position;
            return true;
        }
        while (true) {
            skip();
            std::string key;
            if (!parse_string(key)) return false;
            skip();
            if (position >= text.size() || text[position] != ':') return fail("expected ':'");
            ++position;
            Value member;
            if (!parse_value(member)) return false;
            out.set(key, std::move(member));
            skip();
            if (position < text.size() && text[position] == ',') {
                ++position;
                continue;
            }
            if (position < text.size() && text[position] == '}') {
                ++position;
                return true;
            }
            return fail("expected ',' or '}'");
        }
    }
    if (character == '[') {
        ++position;
        out = Value::array();
        skip();
        if (position < text.size() && text[position] == ']') {
            ++position;
            return true;
        }
        while (true) {
            Value item;
            if (!parse_value(item)) return false;
            out.push(std::move(item));
            skip();
            if (position < text.size() && text[position] == ',') {
                ++position;
                continue;
            }
            if (position < text.size() && text[position] == ']') {
                ++position;
                return true;
            }
            return fail("expected ',' or ']'");
        }
    }
    if (character == '"') {
        std::string value;
        if (!parse_string(value)) return false;
        out = Value(std::move(value));
        return true;
    }
    if (text.compare(position, 4, "true") == 0) {
        position += 4;
        out = Value(true);
        return true;
    }
    if (text.compare(position, 5, "false") == 0) {
        position += 5;
        out = Value(false);
        return true;
    }
    if (text.compare(position, 4, "null") == 0) {
        position += 4;
        out = Value();
        return true;
    }
    return parse_number(out);
}

}  // namespace detail

inline bool Value::parse(const std::string& text, Value& out, std::string& error) {
    detail::Parser parser(text);
    Value value;
    if (!parser.parse_value(value)) {
        error = parser.error;
        return false;
    }
    parser.skip();
    if (parser.position != text.size()) {
        error = "trailing characters at offset " + std::to_string(parser.position);
        return false;
    }
    out = std::move(value);
    return true;
}

inline void Value::write_string(std::string& out, const std::string& text) {
    out.push_back('"');
    for (const char character : text) {
        switch (character) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(character) < 0x20) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x",
                                  static_cast<unsigned char>(character));
                    out += buffer;
                } else {
                    out.push_back(character);
                }
        }
    }
    out.push_back('"');
}

inline void Value::write(std::string& out) const {
    switch (kind_) {
        case Kind::Null: out += "null"; break;
        case Kind::Bool: out += boolean_ ? "true" : "false"; break;
        case Kind::Number: {
            char buffer[40];
            const double rounded = number_;
            if (rounded == static_cast<double>(static_cast<int64_t>(rounded)) &&
                rounded < 1e15 && rounded > -1e15)
                std::snprintf(buffer, sizeof(buffer), "%lld", static_cast<long long>(rounded));
            else
                std::snprintf(buffer, sizeof(buffer), "%.10g", rounded);
            out += buffer;
            break;
        }
        case Kind::Integer: out += std::to_string(integer_); break;
        case Kind::String: write_string(out, text_); break;
        case Kind::Array: {
            out.push_back('[');
            for (size_t index = 0; index < items_.size(); ++index) {
                if (index) out.push_back(',');
                items_[index].write(out);
            }
            out.push_back(']');
            break;
        }
        case Kind::Object: {
            out.push_back('{');
            bool first = true;
            for (const auto& member : members_) {
                if (!first) out.push_back(',');
                first = false;
                write_string(out, member.first);
                out.push_back(':');
                member.second.write(out);
            }
            out.push_back('}');
            break;
        }
    }
}

}  // namespace jsonlite
